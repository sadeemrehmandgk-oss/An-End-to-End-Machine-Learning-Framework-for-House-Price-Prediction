"""
Task 1: Data Collection
Scrapes property listings from Zameen.com for Islamabad
and saves results to zameen_islamabad.csv
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import re
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

HEADERS_LIST = [
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
    },
    {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-GB,en;q=0.5",
        "Connection": "keep-alive",
    },
]

BASE_URL = "https://www.zameen.com"
CITY_PATH = "/Homes/Islamabad-2-1.html"
OUTPUT_CSV = "zameen_islamabad.csv"
TARGET_LISTINGS = 350


def get_page(url: str, retries: int = 3) -> BeautifulSoup | None:
    """Fetch a URL and return a BeautifulSoup object, with retry logic."""
    for attempt in range(retries):
        try:
            headers = random.choice(HEADERS_LIST)
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200:
                return BeautifulSoup(resp.text, "lxml")
            logger.warning("Status %s for %s", resp.status_code, url)
        except requests.RequestException as exc:
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, exc)
        time.sleep(random.uniform(2, 5))
    return None


def parse_price(raw: str) -> float | None:
    """Convert price strings like '1.2 Crore', '75 Lakh' to PKR float."""
    raw = raw.strip().lower()
    multipliers = {"crore": 1e7, "lakh": 1e5, "thousand": 1e3}
    for word, mult in multipliers.items():
        if word in raw:
            number = re.sub(r"[^\d.]", "", raw.replace(word, ""))
            try:
                return float(number) * mult
            except ValueError:
                return None
    clean = re.sub(r"[^\d.]", "", raw)
    try:
        return float(clean)
    except ValueError:
        return None


def parse_area(raw: str) -> tuple[float | None, str | None]:
    """Return (numeric_value, unit) from area strings like '10 Marla', '1 Kanal'."""
    raw = raw.strip().lower()
    match = re.search(r"([\d.]+)\s*(marla|kanal|square feet|sq\.?\s*ft)", raw)
    if match:
        return float(match.group(1)), match.group(2).replace("sq. ft", "sq_ft").replace("sq.ft", "sq_ft")
    return None, None


def parse_listing_detail(detail_url: str) -> dict:
    """Scrape a single listing's detail page for extra features."""
    extras = {
        "built_in_year": None,
        "parking_spaces": None,
        "servant_quarters": None,
        "store_rooms": None,
        "kitchens": None,
        "drawing_rooms": None,
    }
    soup = get_page(detail_url)
    if soup is None:
        return extras

    # Zameen detail pages store features in a table / key-value list
    feature_map = {
        "year built": "built_in_year",
        "parking": "parking_spaces",
        "servant quarter": "servant_quarters",
        "store room": "store_rooms",
        "kitchen": "kitchens",
        "drawing room": "drawing_rooms",
    }
    # Try JSON-LD structured data first (faster & more reliable)
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
            if isinstance(data, dict) and data.get("@type") in ("House", "Product", "RealEstateListing"):
                extras["built_in_year"] = data.get("yearBuilt")
        except (json.JSONDecodeError, TypeError):
            pass

    # Fallback: look for feature rows
    for row in soup.select("li, tr, [class*='feature'], [class*='detail']"):
        text = row.get_text(" ", strip=True).lower()
        for keyword, field in feature_map.items():
            if keyword in text and extras[field] is None:
                nums = re.findall(r"\d+", text)
                if nums:
                    extras[field] = int(nums[0])
    return extras


def scrape_listing_cards(soup: BeautifulSoup) -> list[dict]:
    """Extract basic info from listing cards on a search results page."""
    listings = []
    # Zameen uses article tags or div.listing-details-area
    cards = soup.select("li[id^='listing_'], article[class*='listing'], div[class*='property-item']")
    if not cards:
        # Broader fallback
        cards = soup.select("li.hasImage, li[class*='listing']")

    for card in cards:
        record = {}
        # --- Price ---
        for sel in ["span[class*='price']", "div[class*='price']", "[aria-label*='Price']"]:
            el = card.select_one(sel)
            if el:
                record["price_pkr"] = parse_price(el.get_text())
                break

        # --- Area ---
        for sel in ["span[class*='area']", "div[class*='area']", "[aria-label*='Area']"]:
            el = card.select_one(sel)
            if el:
                area_val, area_unit = parse_area(el.get_text())
                record["area_value"] = area_val
                record["area_unit"] = area_unit
                break

        # --- Beds / Baths ---
        for sel in ["span[class*='bedroom']", "[aria-label*='Bedrooms']", "span[class*='bed']"]:
            el = card.select_one(sel)
            if el:
                nums = re.findall(r"\d+", el.get_text())
                record["bedrooms"] = int(nums[0]) if nums else None
                break

        for sel in ["span[class*='bathroom']", "[aria-label*='Bathrooms']", "span[class*='bath']"]:
            el = card.select_one(sel)
            if el:
                nums = re.findall(r"\d+", el.get_text())
                record["bathrooms"] = int(nums[0]) if nums else None
                break

        # --- Location ---
        for sel in ["span[class*='location']", "div[class*='location']", "[class*='area-name']"]:
            el = card.select_one(sel)
            if el:
                record["location"] = el.get_text(strip=True)
                break

        # --- Property type ---
        for sel in ["span[class*='type']", "div[class*='type']", "[class*='property-type']"]:
            el = card.select_one(sel)
            if el:
                record["property_type"] = el.get_text(strip=True)
                break

        record["city"] = "Islamabad"

        # --- Detail URL ---
        link = card.select_one("a[href*='/Property/']") or card.select_one("a[href]")
        if link:
            href = link.get("href", "")
            record["detail_url"] = href if href.startswith("http") else BASE_URL + href

        if record.get("price_pkr") or record.get("area_value"):
            listings.append(record)

    return listings


def get_next_page_url(soup: BeautifulSoup, current_url: str) -> str | None:
    """Return the URL for the next results page, or None if on last page."""
    next_btn = soup.select_one("a[title='Next'], a[rel='next'], li.next a, [class*='next-page'] a")
    if next_btn:
        href = next_btn.get("href", "")
        if href:
            return href if href.startswith("http") else BASE_URL + href
    # Zameen paginates like /Homes/Islamabad-2-2.html, -3.html …
    match = re.search(r"-(\d+)\.html$", current_url)
    if match:
        next_num = int(match.group(1)) + 1
        return re.sub(r"-\d+\.html$", f"-{next_num}.html", current_url)
    return None


def run_scraper(max_pages: int = 20) -> pd.DataFrame:
    all_records: list[dict] = []
    current_url = BASE_URL + CITY_PATH
    page_num = 1

    while current_url and len(all_records) < TARGET_LISTINGS and page_num <= max_pages:
        logger.info("Scraping page %d — %s", page_num, current_url)
        soup = get_page(current_url)
        if soup is None:
            logger.error("Failed to fetch page %d. Stopping.", page_num)
            break

        cards = scrape_listing_cards(soup)
        logger.info("Found %d listings on page %d", len(cards), page_num)

        if not cards:
            logger.warning("No cards found. Zameen may be blocking. Stopping early.")
            break

        # Optionally enrich with detail-page data (slows things down)
        FETCH_DETAILS = False  # Set True for richer dataset; slower
        for card in cards:
            if FETCH_DETAILS and card.get("detail_url"):
                extras = parse_listing_detail(card["detail_url"])
                card.update(extras)
                time.sleep(random.uniform(1, 3))
            all_records.append(card)

        if len(all_records) >= TARGET_LISTINGS:
            break

        next_url = get_next_page_url(soup, current_url)
        if not next_url or next_url == current_url:
            logger.info("No more pages.")
            break
        current_url = next_url
        page_num += 1
        time.sleep(random.uniform(3, 6))  # polite delay between pages

    df = pd.DataFrame(all_records)
    # Drop rows with no price AND no area (completely empty)
    df = df.dropna(subset=["price_pkr", "area_value"], how="all")
    df = df.drop_duplicates(subset=["detail_url"], keep="first") if "detail_url" in df.columns else df
    df.to_csv(OUTPUT_CSV, index=False)
    logger.info("Saved %d listings to %s", len(df), OUTPUT_CSV)
    return df


if __name__ == "__main__":
    df = run_scraper(max_pages=20)
    print(df.head())
    print(f"\nTotal listings collected: {len(df)}")
