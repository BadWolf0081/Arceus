import discord
import requests
import random
import json
import os
from discord.ext import commands, tasks
from openai import AsyncOpenAI
from collections import defaultdict
from datetime import datetime, timedelta
from PIL import Image, ImageDraw, ImageOps
from io import BytesIO
import asyncio
import aiohttp
import configparser
import time
import base64
import re
import traceback
from urllib.parse import urljoin

# ------------------------------------------------------------------
# Load configuration from config.ini
# ------------------------------------------------------------------
config = configparser.ConfigParser()
config.read("config.ini")

DISCORD_BOT_TOKEN = config.get("discord", "bot_token")
ALLOWED_CHANNEL_ID = int(config.get("discord", "allowed_channel_id"))
TRIVIA_DRAW_ROLE_ID = int(config.get("discord", "trivia_draw_role_id"))
OPENAI_API_KEY = config.get("openai", "api_key")
OPENAI_IMAGE_MODEL = config.get("openai", "image_model", fallback="gpt-image-2.6-sunburst")
waiting_image_url = config.get("bot", "waiting_image_url")
ADMIN_USER_ID = config.getint("bot", "admin_user_id", fallback=-1)
DRAGONITE_API_URL = config.get("dragonite", "api_url", fallback="").rstrip("/")
DRAGONITE_USERNAME = config.get("dragonite", "username", fallback="")
DRAGONITE_PASSWORD = config.get("dragonite", "password", fallback="")

# ------------------------------------------------------------------
# Set up OpenAI API (no change needed for AsyncOpenAI)
# ------------------------------------------------------------------
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

# ------------------------------------------------------------------
# In-memory context stores
# ------------------------------------------------------------------
user_context = defaultdict(list)
user_last_activity = {}
user_last_image = {}

intents = discord.Intents.default()
intents.messages = True
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

# ------------------------------------------------------------------
# Points System Helpers
# ------------------------------------------------------------------
POINTS_FILE = "points.json"

def load_points():
    if not os.path.exists(POINTS_FILE):
        return {}
    try:
        with open(POINTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {}

def save_points(points_dict):
    with open(POINTS_FILE, "w", encoding="utf-8") as f:
        json.dump(points_dict, f, indent=2, ensure_ascii=False)

def get_level(points):
    level = 1
    threshold = 500
    while points >= threshold:
        level += 1
        threshold *= 2
    return level

def get_next_level_threshold(points):
    threshold = 500
    while points >= threshold:
        threshold *= 2
    return threshold

# ---------------------------
# Global Trivia Variables (updated for points)
# ---------------------------
current_trivia = None  # {'question': str, 'answer': str, 'start_time': float, 'current_points': int, 'incorrect_count': int}
trivia_active = False
players_with_correct_answers = set()

# ------------------------------------------------------------------
# Optional JSON Helpers for storing winners
# ------------------------------------------------------------------
def load_trivia_winners():
    """
    Loads a list of winners from trivia_winners.json.
    If the file doesn't exist or is invalid, returns an empty list.
    """
    if not os.path.exists("trivia_winners.json"):
        return []
    try:
        with open("trivia_winners.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []

def save_trivia_winners(winners_list):
    """
    Saves the provided list of winners to trivia_winners.json.
    """
    with open("trivia_winners.json", "w", encoding="utf-8") as f:
        json.dump(winners_list, f, indent=2, ensure_ascii=False)

# ---------------------------
# Utility Functions & Tasks
# ---------------------------
def is_allowed_channel(channel_id):
    return channel_id == ALLOWED_CHANNEL_ID

def update_last_activity(user_id):
    user_last_activity[user_id] = datetime.now()

async def fetch_area_by_name(session, area_name):
    status_url = "http://127.0.0.1:7272/status/"
    async with session.get(status_url, timeout=8) as resp:
        if resp.status not in (200, 202):
            raise RuntimeError(f"Could not fetch area list (HTTP {resp.status}).")

        data = await resp.json()
        area = next(
            (a for a in data.get("areas", []) if a.get("name", "").lower() == area_name.lower()),
            None
        )
        return area

def get_dragonite_origin_url():
    return DRAGONITE_API_URL.split("#", 1)[0].rstrip("/")

def log_error(message, exc=None):
    timestamp = datetime.now().isoformat(timespec="seconds")
    log_lines = [f"[{timestamp}] {message}"]
    if exc is not None:
        log_lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    log_lines.append("")
    with open("errors.log", "a", encoding="utf-8") as log_file:
        log_file.write("\n".join(log_lines))

async def login_to_dragonite(session):
    if not DRAGONITE_API_URL or not DRAGONITE_USERNAME or not DRAGONITE_PASSWORD:
        raise RuntimeError("Dragonite API settings are not configured.")

    origin_url = get_dragonite_origin_url()
    login_page_url = f"{origin_url}/#/login"
    print(f"[startquest] Dragonite base URL: {DRAGONITE_API_URL}")
    print(f"[startquest] Dragonite origin URL: {origin_url}")
    print(f"[startquest] Dragonite login page URL: {login_page_url}")
    print(f"[startquest] Dragonite login username: {DRAGONITE_USERNAME}")
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        error_message = (
            "Playwright is not installed. Add it to requirements and install browser binaries before using startquest."
        )
        log_error(error_message, exc)
        raise RuntimeError(error_message) from exc

    print("[startquest] Opening Dragonite login page in browser context")
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox"],
            )
        except Exception as exc:
            error_message = (
                "Playwright failed to launch Chromium. The host is likely missing Linux browser libraries "
                "required by the Playwright runtime."
            )
            print(f"[startquest] {error_message}")
            log_error(error_message, exc)
            raise RuntimeError(error_message) from exc
        try:
            context = await browser.new_context()
            page = await context.new_page()
            await page.goto(login_page_url, wait_until="domcontentloaded")
            print(f"[startquest] Dragonite page after goto: {page.url}")
            if "login" not in page.url.lower():
                print("[startquest] Login page did not appear to load as expected.")

            username_selectors = [
                "#username",
                "input[name='username']",
                "input[name='user']",
                "input[type='email']",
                "input[type='text']",
            ]
            password_selectors = [
                "#password",
                "input[name='password']",
                "input[type='password']",
            ]
            submit_selectors = [
                "button[type='submit']",
                "input[type='submit']",
                "button:has-text('Login')",
                "button:has-text('Sign in')",
            ]

            async def resolve_selector(selectors, label):
                for selector in selectors:
                    try:
                        await page.wait_for_selector(selector, state="visible", timeout=4000)
                        return selector
                    except Exception:
                        continue

                page_title = await page.title()
                page_content = await page.content()
                log_error(
                    f"Could not locate {label} on Dragonite login page. URL={page.url}, title={page_title}"
                )
                log_error(f"Dragonite login HTML snapshot (first 2000 chars): {page_content[:2000]}")
                raise RuntimeError(
                    f"Could not locate {label} on Dragonite login page. Check errors.log for HTML snapshot."
                )

            username_selector = await resolve_selector(username_selectors, "username field")
            password_selector = await resolve_selector(password_selectors, "password field")
            submit_selector = await resolve_selector(submit_selectors, "submit button")

            print(f"[startquest] Using username selector: {username_selector}")
            print(f"[startquest] Using password selector: {password_selector}")
            print(f"[startquest] Using submit selector: {submit_selector}")

            await page.fill(username_selector, DRAGONITE_USERNAME)
            await page.fill(password_selector, DRAGONITE_PASSWORD)
            print("[startquest] Submitting Dragonite login form")
            await page.click(submit_selector)
            try:
                await page.wait_for_load_state("networkidle", timeout=10000)
            except Exception:
                # Some SPA logins do not reach network idle quickly; continue with state checks.
                pass
            print(f"[startquest] Dragonite page after submit: {page.url}")
            print(f"[startquest] Dragonite page title after submit: {await page.title()}")

            login_result = await page.locator("body").inner_text()
            print(f"[startquest] Dragonite login page body after submit: {login_result[:500]}")

            login_success = False
            for _ in range(5):
                current_url = page.url.lower()
                current_body = (await page.locator("body").inner_text()).lower()
                if "login" not in current_url or "logout" in current_body:
                    login_success = True
                    break
                await asyncio.sleep(1)

            if not login_success:
                error_message = "Dragonite still appears to be on the login page after submission."
                print(f"[startquest] {error_message}")
                page_title = await page.title()
                page_content = await page.content()
                log_error(f"{error_message} URL={page.url}, title={page_title}")
                log_error(f"Dragonite post-submit HTML snapshot (first 2000 chars): {page_content[:2000]}")
                raise RuntimeError(error_message)

            storage_state = await context.storage_state()
            print(f"[startquest] Dragonite auth cookies captured: {len(storage_state.get('cookies', []))}")
            return storage_state
        finally:
            await browser.close()

async def start_dragonite_quest(session, area_id, storage_state=None):
    origin_url = get_dragonite_origin_url()
    quest_url = f"{origin_url}/api/quest/{area_id}/start"
    print(f"[startquest] Dragonite quest URL: {quest_url}")
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        error_message = (
            "Playwright is not installed. Add it to requirements and install browser binaries before using startquest."
        )
        log_error(error_message, exc)
        raise RuntimeError(error_message) from exc

    print("[startquest] Opening Dragonite quest URL in browser context")
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox"],
            )
        except Exception as exc:
            error_message = (
                "Playwright failed to launch Chromium. The host is likely missing Linux browser libraries "
                "required by the Playwright runtime."
            )
            print(f"[startquest] {error_message}")
            log_error(error_message, exc)
            raise RuntimeError(error_message) from exc
        try:
            context = await browser.new_context(storage_state=storage_state)
            page = await context.new_page()
            response = await page.goto(quest_url, wait_until="domcontentloaded")
            response_text = await page.locator("body").inner_text()
            status_code = response.status if response else None
            print(f"[startquest] Dragonite quest response status: {status_code}")
            print(f"[startquest] Dragonite quest response url: {page.url}")
            print(f"[startquest] Dragonite quest response body: {response_text[:500]}")
            if "login" in page.url.lower():
                error_message = "Quest start redirected back to login page. Authentication likely failed."
                log_error(error_message)
                raise RuntimeError(error_message)
            if status_code not in (200, 202, 204):
                error_message = f"Quest start failed (HTTP {status_code}) at {page.url}"
                log_error(error_message)
                raise RuntimeError(error_message)
            return response_text
        finally:
            await browser.close()

@tasks.loop(minutes=1)
async def auto_reset_inactive_users():
    now = datetime.now()
    inactive_users = [
        user_id for user_id, last_activity in user_last_activity.items()
        if now - last_activity > timedelta(minutes=5)
    ]
    for user_id in inactive_users:
        if user_id in user_context:
            del user_context[user_id]
        del user_last_activity[user_id]
        if user_id in user_last_image:
            del user_last_image[user_id]

@bot.event
async def on_ready():
    print(f"Bot is ready and logged in as {bot.user}")
    auto_reset_inactive_users.start()

# ------------------------------------------------------------------
# Dynamic Pokemon Trivia Commands (One Correct Answer Only)
# ------------------------------------------------------------------

@bot.command()
async def trivia(ctx):
    """
    Fetch a random Pokémon from the PokéAPI, build multiple hints (2 or 3),
    and present them together. Hints are based on:
      - (Optional) Partial flavor text snippet (with name hidden)
      - Color
      - Type(s)
      - Habitat
      - Ability to evolve (or not)
    We do NOT use base stats or moves.
    If the Pokédex snippet contains the Pokémon's name, we hide it.
    """
    if not is_allowed_channel(ctx.channel.id):
        return

    global current_trivia, trivia_active, players_with_correct_answers

    # If a trivia question is already active, repeat the same question
    if trivia_active and current_trivia is not None:
        await ctx.send(
            f"There is still an active trivia question!\n\n"
            f"{current_trivia['question']}\n\n"
            f"Use `!answer <Pokémon Name>` to answer!"
        )
        return

    # Clear any previous correct answers for this new question
    players_with_correct_answers.clear()

    # 1) Pick a random Pokémon
    pokemon_id = random.randint(1, 1010)  # Adjust as needed
    url_species = f"https://pokeapi.co/api/v2/pokemon-species/{pokemon_id}"
    url_pokemon = f"https://pokeapi.co/api/v2/pokemon/{pokemon_id}"

    async with aiohttp.ClientSession() as session:
        async with session.get(url_species) as resp:
            species_data = await resp.json()
        async with session.get(url_pokemon) as resp:
            pokemon_data = await resp.json()

    # We'll need the name to hide it from the snippet
    pokemon_name = species_data["name"].lower()

    # 2) Gather potential hints
    hints = []

    # (A) PARTIAL Flavor Text (Optional, truncated), with name redaction
    english_flavors = [
        f["flavor_text"].replace("\n", " ").replace("\f", " ")
        for f in species_data.get("flavor_text_entries", [])
        if f["language"]["name"] == "en"
    ]
    if english_flavors:
        # Pick a random flavor text
        full_flavor = random.choice(english_flavors)

        # Hide the Pokémon name if it appears (case-insensitive).
        # We'll replace any match of the name (even partial substring) with "*****".
        # More sophisticated approaches can handle word boundaries, plurals, etc.
        redacted_flavor = re.sub(
            re.escape(pokemon_name),
            "*****",
            full_flavor,
            flags=re.IGNORECASE
        )

        # Now truncate the snippet to avoid giving away too much
        snippet_length = 50  # how many characters to show
        if len(redacted_flavor) > snippet_length:
            partial_flavor = redacted_flavor[:snippet_length].rstrip() + "..."
        else:
            partial_flavor = redacted_flavor

        hints.append(f"Pokédex snippet: \"{partial_flavor}\"")

    # (B) Color
    color_info = species_data.get("color")
    if color_info and color_info.get("name"):
        color_name = color_info["name"]
        hints.append(f"This Pokémon is primarily **{color_name}** in color.")

    # (C) Type(s)
    type_entries = pokemon_data.get("types", [])
    if type_entries:
        type_names = [t["type"]["name"] for t in type_entries]
        if len(type_names) == 1:
            hints.append(f"It is a **{type_names[0]}**-type Pokémon.")
        else:
            joined_types = " and ".join(type_names)
            hints.append(f"It has **{joined_types}** typing.")

    # (D) Habitat
    habitat_info = species_data.get("habitat")
    if habitat_info and habitat_info.get("name"):
        hints.append(f"Habitat is **{habitat_info['name']}**")

    # (E) Ability to evolve or not
    evolves_from = species_data.get("evolves_from_species")
    if evolves_from is None:
        # Possibly a base form or single-stage Pokémon; let's see if it can evolve further.
        evolution_chain_url = species_data["evolution_chain"]["url"]
        async with aiohttp.ClientSession() as session:
            async with session.get(evolution_chain_url) as resp:
                chain_data = await resp.json()

        def can_evolve(chain):
            """Returns True if there's a next evolution from 'chain' for this Pokémon's name."""
            if chain["species"]["name"].lower() == pokemon_name:
                return len(chain["evolves_to"]) > 0
            for evo in chain["evolves_to"]:
                if can_evolve(evo):
                    return True
            return False

        if can_evolve(chain_data["chain"]):
            hints.append("It **can evolve further** into another Pokémon.")
        else:
            hints.append("It **does not evolve further**.")
    else:
        # It's an evolved form
        evolves_from_name = evolves_from["name"]
        hints.append(f"This Pokémon evolved from **{evolves_from_name}**.")

    # 3) Randomly pick 4 or 5 hints
    num_hints = random.randint(4, 5)
    random.shuffle(hints)
    if len(hints) >= num_hints:
        selected_hints = hints[:num_hints]
    else:
        selected_hints = hints

    if not selected_hints:
        # Fallback if no hints are available (very unlikely)
        question_text = "Which Pokémon is it? (No hints found!)"
    else:
        # Combine them into a multi-line question
        lines = []
        for i, h in enumerate(selected_hints, start=1):
            lines.append(f"**Hint #{i}:** {h}")
        question_text = "Which Pokémon matches these hints?\n" + "\n".join(lines)

    # 4) Save final question & answer in global context
    current_trivia = {
        "question": question_text,
        "answer": pokemon_name,  # We already lowered it above
        "start_time": time.time(),
        "current_points": 100,
        "incorrect_count": 0
    }

    # Mark the trivia as active
    trivia_active = True

    # Send the hints as the question
    await ctx.send(
        f"**Pokémon Trivia Time!**\n{question_text}\n\n"
        f"Use `!answer <Pokémon Name>` to answer!"
    )

@bot.command()
async def answer(ctx, *, user_answer: str = None):
    """
    Command to answer the currently active trivia question.
    Once someone answers correctly, we stop accepting answers (clear current_trivia).
    """
    if not is_allowed_channel(ctx.channel.id):
        return

    global current_trivia, players_with_correct_answers, trivia_active

    # If there's no active trivia or it's already answered
    if not current_trivia or not trivia_active:
        await ctx.send("There is no active trivia question or it's already been answered! Use `!trivia` to start another.")
        return

    if not user_answer:
        await ctx.send("Please provide a Pokémon name after `!answer`.")
        return

    user_id = str(ctx.author.id)
    points_dict = load_points()

    # If already answered correctly this round
    if ctx.author.id in players_with_correct_answers:
        await ctx.send("You've already answered correctly for this question. Only one entry per member!")
        return

    # Calculate time since question posted
    now = time.time()
    elapsed = now - current_trivia["start_time"]

    # Points for correct answer: 100 - (5 points per 15s elapsed)
    time_penalty = int(elapsed // 15) * 5
    points = max(0, 100 - time_penalty)

    # Initialize prize pool if not present
    if "prize_pool" not in current_trivia:
        current_trivia["prize_pool"] = 0

    # Check answer
    if user_answer.lower().strip() == current_trivia["answer"]:
        players_with_correct_answers.add(ctx.author.id)
        # Award points (including prize pool)
        prev_points = points_dict.get(user_id, 0)
        total_award = points + current_trivia.get("prize_pool", 0)
        new_points = prev_points + total_award
        points_dict[user_id] = new_points
        save_points(points_dict)

        # Level up check
        prev_level = get_level(prev_points)
        new_level = get_level(new_points)
        if new_level > prev_level:
            await ctx.send(f"🎉 Congratulations {ctx.author.mention}, you reached **Level {new_level}** with {new_points} points! 🎉")

        if current_trivia["prize_pool"] > 0:
            await ctx.send(
                f"**Correct!** {ctx.author.mention}, you earned {points} points + {current_trivia['prize_pool']} bonus points from the prize pool. (Total: {new_points})"
            )
        else:
            await ctx.send(f"**Correct!** {ctx.author.mention}, you earned {points} points. (Total: {new_points})")
        current_trivia = None
        trivia_active = False
    else:
        # Incorrect answer: subtract 10 points, but not below 0, and add to prize pool
        prev_points = points_dict.get(user_id, 0)
        deduction = min(10, prev_points)
        new_points = max(0, prev_points - 10)
        points_dict[user_id] = new_points
        save_points(points_dict)
        current_trivia["incorrect_count"] += 1
        current_trivia["prize_pool"] = current_trivia.get("prize_pool", 0) + deduction
        await ctx.send(
            f"**Incorrect**, {ctx.author.mention}! 10 points have been deducted and added to the prize pool for this question. "
            f"(Total: {new_points}) Try again."
        )

# ------------------------------------------------------------------
# Example of Other Commands (Ask, Strategy, etc.)
# ------------------------------------------------------------------
@bot.command()
async def ask(ctx, *, query: str = None):
    if not is_allowed_channel(ctx.channel.id):
        return
    if not query:
        await ctx.send("Please provide a question or query after `!ask`.")
        return

    # --- Workers intent detection ---
    # Example: "how many workers are active in Brampton"
    match = re.search(r"workers.*in ([\w\s\-]+)", query, re.IGNORECASE)
    if match:
        areaname = match.group(1).strip()
        # Reuse the logic from !workers
        status_url = "http://127.0.0.1:7272/status/"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(status_url, timeout=8) as resp:
                    if resp.status not in (200, 202):
                        await ctx.send(f"Could not fetch worker status (HTTP {resp.status}).")
                        return
                    try:
                        data = await resp.json()
                    except Exception:
                        await ctx.send("Failed to parse worker status JSON.")
                        return

                    area = next(
                        (a for a in data.get("areas", []) if a.get("name", "").lower() == areaname.lower()),
                        None
                    )
                    if not area:
                        await ctx.send(f"Area '{areaname}' not found.")
                        return

                    total_expected = 0
                    total_active = 0
                    for wm in area.get("worker_managers", []):
                        total_expected += wm.get("expected_workers", 0)
                        total_active += wm.get("active_workers", 0)

                    await ctx.send(
                        f"**{area.get('name', areaname)}**: {total_active}/{total_expected} workers active."
                    )
                    return  # Don't continue to OpenAI if handled
        except Exception as e:
            await ctx.send(f"Error fetching worker info: {e}")
            return

    # --- Normal OpenAI logic below (unchanged) ---
    user_id = str(ctx.author.id)
    context = user_context[user_id]
    if not context:
        context.append({
            "role": "system",
            "content": (
                f"You are a Pokemon themed Discord bot named '{bot.user.name}'. "
                f"You were invented by BadWolf. You will answer queries, generate images, etc."
                f"You are currently hold a contest where members can use !trivia for a question and !answer to reply, if answered correct you are holding their names in a list for a future draw with prize yet to be determined."
                f"Members are allowed one entry in the draw only but are encouraged to help other members answer correctly as well."
                f"Non-Members (People who aren't subscribed to PokeScans) are still allowed to play but not allowed to win prizes, they will be skipped if drawn"
            )
        })

    context.append({"role": "user", "content": query})
    update_last_activity(user_id)

    try:
        max_token_limit = 4000
        while len(str(context)) > max_token_limit:
            context.pop(1)

        # Use the latest OpenAI chat completions endpoint
        response = await openai_client.chat.completions.create(
            model="gpt-4o",
            messages=context
        )
        reply = response.choices[0].message.content.strip()
        context.append({"role": "assistant", "content": reply})

        if len(reply) > 2000:
            chunks = []
            while len(reply) > 2000:
                split_index = reply[:2000].rfind(" ")
                chunks.append(reply[:split_index])
                reply = reply[split_index:].strip()
            chunks.append(reply)
            for chunk in chunks:
                await ctx.send(chunk)
        else:
            await ctx.send(reply)

    except Exception as e:
        await ctx.send(f"An error occurred: {e}")
        
@bot.command()
async def draw(ctx):
    """
    Randomly pick a winner from trivia_winners.json.
    Only members with the specified role ID can use this.
    """
    # 1) Check if the user has the allowed role
    user_role_ids = [role.id for role in ctx.author.roles]
    if TRIVIA_DRAW_ROLE_ID not in user_role_ids:
        await ctx.send("You do not have permission to use this command.")
        return

    # 2) Load winners from file
    winners_list = load_trivia_winners()  # e.g. [{"name": "SomeUser", "id": "1234"}, ...]

    if not winners_list:
        await ctx.send("No winners found in trivia_winners.json.")
        return

    # 3) Pick a random winner
    selected_winner = random.choice(winners_list)

    # 4) Construct a mention for the selected winner
    #    We attempt to mention them using their user ID.
    winner_mention = f"<@{selected_winner['id']}>"

    # 5) Announce it!
    await ctx.send(
        f"**The randomly selected trivia winner is** {winner_mention} "
        f"(Discord Name: {selected_winner['name']})!"
    )


@bot.command()
async def strategy(ctx, *, pokemon: str = None):
    if not pokemon:
        await ctx.send("Please specify a Pokémon to get battle strategies and counters. For example: `!strategy Charizard`.")
        return
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Pokémon battle strategist with expertise in Pokémon Go mechanics. "
                        "Given a Pokémon, provide its best battle strategies, including move sets, types, and abilities. "
                        "Then suggest the top 6 Pokémon counters with reasons why they are effective."
                    )
                },
                {"role": "user", "content": f"Provide strategies and counters for battling {pokemon}."}
            ]
        )
        reply = response.choices[0].message.content
        await ctx.send(f"Battle strategies and counters for **{pokemon}**:\n{reply}")
    except Exception as e:
        await ctx.send(f"An error occurred while generating the strategy: {e}")

@bot.command()
async def team(ctx, *, theme: str = None):
    if not theme:
        await ctx.send("Please specify a theme for your team. For example: `!team water type`.")
        return
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Pokémon expert. Generate a creative Pokémon team of 6 "
                        "based on the given theme. Include reasons why each fits the theme."
                    )
                },
                {"role": "user", "content": f"Create a Pokémon team based on the theme: {theme}."}
            ]
        )
        reply = response.choices[0].message.content
        await ctx.send(f"Here’s a Pokémon team for the theme **{theme}**:\n{reply}")
    except Exception as e:
        await ctx.send(f"An error occurred while generating the team: {e}")

@bot.command()
async def image(ctx, *, prompt: str = None):
    if not is_allowed_channel(ctx.channel.id):
        return
    if not prompt:
        await ctx.send("Please provide a description of the image you want to generate.")
        return

    user_id = str(ctx.author.id)
    context = user_context[user_id]

    if not context:
        context.append({
            "role": "system",
            "content": (
                "You are a professional AI image generator. Generate images based on the user's prompts. "
                "Each new prompt builds on the previous unless reset."
            )
        })

    context.append({"role": "user", "content": prompt})
    waiting_message = await ctx.send("Generating your image, please wait... 🔄")

    try:
        combined_prompt = " ".join(msg["content"] for msg in context if msg["role"] == "user")
        response = await openai_client.images.generate(
            model=OPENAI_IMAGE_MODEL,
            prompt=combined_prompt,
            n=1,
            size="1024x1024"
        )
        # GPT Image models return base64-encoded images in response.data[0].b64_json
        image_b64 = getattr(response.data[0], "b64_json", None)
        if not image_b64:
            await waiting_message.edit(content="Sorry, no image was returned by the API.")
            return

        # Decode and save the image to a file
        image_bytes = base64.b64decode(image_b64)
        filename = f"gpt_image_{user_id}.png"
        with open(filename, "wb") as f:
            f.write(image_bytes)

        user_last_image[user_id] = filename

        # Send the image file to Discord
        file = discord.File(filename, filename="generated.png")
        await waiting_message.edit(content="Here is your image:")
        await ctx.send(file=file)
    except Exception as e:
        if "content_policy_violation" in str(e):
            await waiting_message.edit(content=(
                "Your request seems to have violated content policies. "
                "Please try rephrasing your request."
            ))
        else:
            await waiting_message.edit(content=f"An error occurred while generating the image: {e}")

@bot.command()
async def reset(ctx):
    if not is_allowed_channel(ctx.channel.id):
        return
    user_id = str(ctx.author.id)
    user_context.pop(user_id, None)
    user_last_activity.pop(user_id, None)
    user_last_image.pop(user_id, None)
    await ctx.send("Your conversation history and image history have been reset.")

@bot.command()
async def edit(ctx, *, prompt: str = None):
    """
    Edit the last generated image using a user-supplied prompt.
    """
    if not is_allowed_channel(ctx.channel.id):
        return
    if not prompt:
        await ctx.send("Please provide a description of how you want to edit the image.")
        return

    user_id = str(ctx.author.id)
    if user_id not in user_last_image:
        await ctx.send("No previously generated image found to edit. Please generate an image first using !image.")
        return

    image_path = user_last_image[user_id]
    try:
        with open(image_path, "rb") as f:
            image_data = f.read()

        # Create a blank mask (edit the whole image)
        mask = Image.new("L", (1024, 1024), 255)
        with BytesIO() as mask_stream:
            mask.save(mask_stream, format="PNG")
            mask_stream.seek(0)
            mask_data = mask_stream.read()

        waiting_message = await ctx.send("Editing your image, please wait... 🔄")

        # Pass files as (filename, bytes, mimetype)
        response = await openai_client.images.edit(
            model=OPENAI_IMAGE_MODEL,
            image=("image.png", image_data, "image/png"),
            mask=("mask.png", mask_data, "image/png"),
            prompt=prompt,
            n=1,
            size="1024x1024"
        )
        image_b64 = getattr(response.data[0], "b64_json", None)
        if not image_b64:
            await waiting_message.edit(content="Sorry, no edited image was returned by the API.")
            return

        edited_bytes = base64.b64decode(image_b64)
        edited_filename = f"gpt_image_edit_{user_id}.png"
        with open(edited_filename, "wb") as f:
            f.write(edited_bytes)

        user_last_image[user_id] = edited_filename

        file = discord.File(edited_filename, filename="edited.png")
        await waiting_message.edit(content="Here is your edited image:")
        await ctx.send(file=file)
    except Exception as e:
        await ctx.send(f"An error occurred while editing the image: {e}")

@bot.command()
async def translate(ctx, language: str, *, text: str = None):
    if not language or not text:
        await ctx.send("Please provide both the target language and the text to translate. Example: `!translate French Hello!`")
        return
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional translator. Translate the following text into the specified language."
                },
                {
                    "role": "user",
                    "content": f"Translate this text into {language}: {text}"
                }
            ]
        )
        translation = response.choices[0].message.content.strip()
        await ctx.send(f"**Translated to {language}:**\n{translation}")
    except Exception as e:
        await ctx.send(f"An error occurred while translating: {e}")

# ------------------------------------------------------------------
# Points Command
# ------------------------------------------------------------------
@bot.command()
async def points(ctx):
    user_id = str(ctx.author.id)
    points_dict = load_points()
    user_points = points_dict.get(user_id, 0)
    user_level = get_level(user_points)
    next_level = get_next_level_threshold(user_points)
    await ctx.send(
        f"{ctx.author.mention}, you have **{user_points}** points. "
        f"Level: **{user_level}**. "
        f"Next level at {next_level} points."
    )

@bot.command()
async def leaderboard(ctx):
    """
    Show the top 10 users by points in a Discord embed, using their Discord names if possible.
    """
    points_dict = load_points()
    if not points_dict:
        await ctx.send("No points have been recorded yet.")
        return

    # Sort users by points descending
    top_users = sorted(points_dict.items(), key=lambda x: x[1], reverse=True)[:10]

    embed = discord.Embed(
        title="🏆 Leaderboard: Top 10 Trainers 🏆",
        color=discord.Color.gold(),
        description="Here are the top 10 users by points!"
    )

    leaderboard_text = ""
    for idx, (user_id, points) in enumerate(top_users, start=1):
        level = get_level(points)
        member = ctx.guild.get_member(int(user_id))
        if member:
            name = member.display_name
        else:
            try:
                user = await bot.fetch_user(int(user_id))
                name = user.name
            except Exception:
                name = f"User {user_id}"
        leaderboard_text += (
            f"{idx}. {name}\n"
            f"Level: {level}\n"
            f"Points: {points}\n"
        )

    embed.description = f"Here are the top 10 users by points!\n\n{leaderboard_text}"
    await ctx.send(embed=embed)
@bot.command()
async def scanstatus(ctx):
    """
    Check if specific websites are up and running and report their status.
    Shows a red X for each site initially, then updates to a green check as each site is confirmed up.
    For dragonite2, also shows (active_workers/expected_workers) from all areas.
    """
    sites = [
        ("https://map.pokescans.ca", "Map Services"),
        ("https://rotom2.pokescans.ca", "Device Controller"),
        ("https://dragonite2.pokescans.ca", "Worker Controller"),
        # Data Receiver will be added after Worker Controller
        # Juniper Core will be added before Juniper Website
        ("https://juniper2.pokescans.ca", "Juniper Website"),
    ]

    status_emojis = {True: "🟩", False: "❌"}
    site_status = {url: False for url, _ in sites}

    # Insert Data Receiver after Worker Controller
    data_receiver_index = 3  # After Worker Controller (index 2)
    sites.insert(data_receiver_index, ("http://127.0.0.1:9001/health", "Data Receiver"))

    # Insert Juniper Core before Juniper Website (which is now renamed)
    juniper_core_index = len(sites) - 1  # Before last (Juniper Website)
    sites.insert(juniper_core_index, ("http://192.168.3.120:3030/health", "Juniper Core"))

    # Initial embed with all red X's
    embed = discord.Embed(
        title="Pokescans Service Status",
        color=discord.Color.orange(),
        description="Checking service status. Please wait..."
    )
    for url, desc in sites:
        embed.add_field(
            name=desc,
            value=f"{status_emojis[False]} {desc}",
            inline=False
        )
    status_message = await ctx.send(embed=embed)

    async def check_site(url, desc):
        # Special handling for Worker Controller: check website, then local status
        if desc == "Worker Controller":
            public_url = "https://dragonite2.pokescans.ca"
            health_url = "http://127.0.0.1:9001/health"
            status_url = "http://127.0.0.1:7272/status/"
            try:
                async with aiohttp.ClientSession() as session:
                    # 1. Check if the public website is up
                    print(f"[scanstatus] {desc}: Checking public site at {public_url}")
                    async with session.get(public_url, timeout=8) as resp:
                        print(f"[scanstatus] {desc}: Public site GET {public_url} status {resp.status}")
                        if resp.status != 200:
                            print(f"[scanstatus] {desc}: Public site check failed with status {resp.status}")
                            return False, f" (public site {resp.status})"
                    # 2. Check health endpoint for status/version
                    print(f"[scanstatus] {desc}: Checking health at {health_url}")
                    async with session.get(health_url, timeout=8) as resp:
                        if resp.status != 200:
                            print(f"[scanstatus] {desc}: Health check failed with status {resp.status}")
                            return False, f" (health {resp.status})"
                        health_data = await resp.json()
                        health_status = health_data.get("status", "unknown")
                        health_version = health_data.get("version")
                    # 3. Check local status endpoint for workers
                    print(f"[scanstatus] {desc}: Checking local status at {status_url}")
                    async with session.get(status_url, timeout=8) as resp:
                        status_text = await resp.text()
                        print(f"[scanstatus] {desc}: Status GET {status_url} status {resp.status}, body: {status_text[:200]}")
                        if resp.status not in (200, 202):
                            print(f"[scanstatus] {desc}: Status fetch failed with status {resp.status} at {status_url}")
                            return False, f" (status fetch failed: {resp.status})"
                        try:
                            data = await resp.json()
                        except Exception as json_exc:
                            print(f"[scanstatus] {desc}: Failed to parse JSON from status at {status_url}: {json_exc}")
                            return False, " (status not JSON)"
                        # Sum up all expected_workers and active_workers from all areas and all worker_managers
                        total_expected = 0
                        total_active = 0
                        for area in data.get("areas", []):
                            for wm in area.get("worker_managers", []):
                                total_expected += wm.get("expected_workers", 0)
                                total_active += wm.get("active_workers", 0)
                        # Compose the status string
                        version_str = f", version: {health_version}" if health_version else ""
                        return True, f" (status: {health_status}{version_str}) ({total_active}/{total_expected} workers)"
            except Exception as e:
                import traceback
                print(f"[scanstatus] {desc}: Exception during public/local status fetch: {e}")
                traceback.print_exc()
                return False, " (worker status error)"
        # Special handling for Data Receiver
        elif desc == "Data Receiver":
            health_url = "http://127.0.0.1:9001/health"
            try:
                async with aiohttp.ClientSession() as session:
                    print(f"[scanstatus] {desc}: Checking health at {health_url}")
                    async with session.get(health_url, timeout=8) as resp:
                        if resp.status != 200:
                            print(f"[scanstatus] {desc}: Health check failed with status {resp.status}")
                            return False, f" (health {resp.status})"
                        health_data = await resp.json()
                        health_status = health_data.get("status", "unknown")
                        health_version = health_data.get("version")
                        if health_version:
                            return True, f" (status: {health_status}, version: {health_version})"
                        else:
                            return True, f" (status: {health_status})"
            except Exception as e:
                print(f"[scanstatus] {desc}: Exception during health check: {e}")
                return False, " (health error)"
        # Special handling for Juniper Core
        elif desc == "Juniper Core":
            health_url = "http://192.168.3.120:3030/health"
            try:
                async with aiohttp.ClientSession() as session:
                    print(f"[scanstatus] {desc}: Checking health at {health_url}")
                    async with session.get(health_url, timeout=8) as resp:
                        if resp.status != 200:
                            print(f"[scanstatus] {desc}: Health check failed with status {resp.status}")
                            return False, f" (health {resp.status})"
                        health_data = await resp.json()
                        webserver_status = health_data.get("webserver", "unknown")
                        return True, f" (status: {webserver_status})"
            except Exception as e:
                print(f"[scanstatus] {desc}: Exception during health check: {e}")
                return False, " (health error)"
        # Special handling for Map Services health check
        elif desc == "Map Services":
            map_health_url = "http://192.168.3.120:8080/api/health"
            try:
                async with aiohttp.ClientSession() as session:
                    print(f"[scanstatus] {desc}: Checking health at {map_health_url}")
                    async with session.get(map_health_url, timeout=8) as resp:
                        if resp.status != 200:
                            print(f"[scanstatus] {desc}: Health check failed with status {resp.status}")
                            return False, f" (health {resp.status})"
                        health_data = await resp.json()
                        health_status = health_data.get("status", "unknown")
                        health_version = health_data.get("version")
                        if health_version:
                            return True, f" (status: {health_status}, version: {health_version})"
                        else:
                            return True, f" (status: {health_status})"
            except Exception as e:
                print(f"[scanstatus] {desc}: Exception during health check: {e}")
                return False, " (health error)"
        else:
            try:
                async with aiohttp.ClientSession() as session:
                    print(f"[scanstatus] {desc}: Checking {url}")
                    async with session.get(url, timeout=8) as resp:
                        print(f"[scanstatus] {desc}: GET {url} status {resp.status}")
                        if resp.status == 200:
                            return True, ""
                        else:
                            print(f"[scanstatus] {desc}: Site check failed with status {resp.status} at {url}")
                            return False, f" ({resp.status})"
            except Exception as e:
                print(f"[scanstatus] {desc}: Exception during site check for {url}: {e}")
                return False, " (exception)"

    # Check each site and update the embed as results come in
    all_ok = True
    for idx, (url, desc) in enumerate(sites):
        is_up, extra = await check_site(url, desc)
        site_status[url] = is_up
        if not is_up:
            all_ok = False
        value = f"{status_emojis[is_up]} {desc}{extra}"
        embed.set_field_at(
            idx,
            name=desc,
            value=value,
            inline=False
        )
        await status_message.edit(embed=embed)

    # Update description after all checks
    if all_ok:
        embed.description = "All services are running OK."
        embed.color = discord.Color.green()
    else:
        embed.description = "Issues have been detected"
        embed.color = discord.Color.red()
    await status_message.edit(embed=embed)

@bot.command()
async def workers(ctx, *, areaname: str = None):
    """
    Usage: !workers <area name>
    Shows the active/expected workers for the specified area.
    """
    if not areaname:
        await ctx.send("Please provide an area name. Example: `!workers Downtown`")
        return

    status_url = "http://127.0.0.1:7272/status/"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(status_url, timeout=8) as resp:
                if resp.status not in (200, 202):
                    await ctx.send(f"Could not fetch worker status (HTTP {resp.status}).")
                    return
                try:
                    data = await resp.json()
                except Exception as json_exc:
                    await ctx.send("Failed to parse worker status JSON.")
                    return

                # Find the area (case-insensitive match)
                area = next(
                    (a for a in data.get("areas", []) if a.get("name", "").lower() == areaname.lower()),
                    None
                )
                if not area:
                    await ctx.send(f"Area '{areaname}' not found.")
                    return

                total_expected = 0
                total_active = 0
                for wm in area.get("worker_managers", []):
                    total_expected += wm.get("expected_workers", 0)
                    total_active += wm.get("active_workers", 0)

                await ctx.send(
                    f"**{area.get('name', areaname)}**: {total_active}/{total_expected} workers active."
                )
    except Exception as e:
        await ctx.send(f"Error fetching worker info: {e}")

@bot.command()
async def areas(ctx):
    """
    Lists all active area names from the worker status API.
    Also shows the percentage of quests scanned for each area.
    Usage: !areas
    """
    status_url = "http://127.0.0.1:7272/status/"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(status_url, timeout=8) as resp:
                if resp.status not in (200, 202):
                    await ctx.send(f"Could not fetch area list (HTTP {resp.status}).")
                    return
                try:
                    data = await resp.json()
                except Exception:
                    await ctx.send("Failed to parse area list JSON.")
                    return

                areas = [a for a in data.get("areas", []) if a.get("name")]
                if not areas:
                    await ctx.send("No active areas found.")
                    return

                async def get_quest_progress(area):
                    area_id = area.get("id")
                    area_name = area.get("name", "Unknown")
                    if area_id is None:
                        return f"- {area_name}: quest status unavailable"

                    quest_url = f"http://127.0.0.1:7272/status/quest-area/{area_id}"
                    try:
                        async with session.get(quest_url, timeout=8) as quest_resp:
                            if quest_resp.status not in (200, 202):
                                return f"- {area_name}: quest status unavailable (HTTP {quest_resp.status})"

                            try:
                                quest_data = await quest_resp.json()
                            except Exception:
                                return f"- {area_name}: quest status unavailable (invalid JSON)"

                            total = quest_data.get("total", 0)
                            no_ar_quests = quest_data.get("no_ar_quests", 0)
                            if not total:
                                return f"- {area_name}: quest status unavailable"

                            scanned_percent = (no_ar_quests / total) * 100
                            return (
                                f"- {area_name}: {scanned_percent:.1f}% scanned "
                                f"({no_ar_quests}/{total})"
                            )
                    except Exception:
                        return f"- {area_name}: quest status unavailable"

                area_list = "\n".join(await asyncio.gather(*(get_quest_progress(area) for area in areas)))
                await ctx.send(f"**Active Areas:**\n{area_list}")
    except Exception as e:
        await ctx.send(f"Error fetching area list: {e}")

@bot.command()
async def startquest(ctx, *, areaname: str = None):
    """
    Start quests for a specific area using Dragonite.
    Only the configured admin user can use this command.
    """
    if ctx.author.id != ADMIN_USER_ID:
        await ctx.send("You do not have permission to use this command.")
        return

    if not areaname:
        await ctx.send("Please provide an area name. Example: `!startquest Downtown`")
        return

    status_message = await ctx.send(f"Starting quest flow for **{areaname}**...")

    try:
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar()) as session:
            await status_message.edit(content=f"Resolving area **{areaname}**...")
            area = await fetch_area_by_name(session, areaname)
            if not area:
                await status_message.edit(content=f"Area '{areaname}' not found.")
                return

            area_id = area.get("id")
            if area_id is None:
                await status_message.edit(content=f"Area '{area.get('name', areaname)}' does not have a valid ID.")
                return

            await status_message.edit(content=f"Logging into Dragonite for **{area.get('name', areaname)}**...")
            auth_state = await login_to_dragonite(session)

            await status_message.edit(content=f"Starting quests for **{area.get('name', areaname)}** (ID {area_id})...")
            await start_dragonite_quest(session, area_id, auth_state)

            await status_message.edit(content=(
                f"Started quests for **{area.get('name', areaname)}** (ID {area_id})."
            ))
    except Exception as e:
        log_error(f"!startquest failed for area '{areaname}'", e)
        await status_message.edit(content="Error starting quests. Check the bot logs for details.")

# Finally, run the bot
bot.run(DISCORD_BOT_TOKEN)
