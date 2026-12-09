"""Web search (Tavily, DuckDuckGo behind it) and page fetch. The only code that sends anything off the machine."""
from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlsplit

import httpx

TAVILY_URL = "https://api.tavily.com/search"
TAVILY = "Tavily"
BACKUP = "DuckDuckGo"
KEY_VARIABLE = "TAVILY_API_KEY"
SEARCH_TIMEOUT_SECONDS = 10.0
FETCH_DEADLINE_SECONDS = 20.0
FETCH_MAX_BYTES = 2_000_000
FETCH_MAX_REDIRECTS = 5
SNIPPET_CHARS = 300
URL_PATTERN = re.compile(r"https?://[^\s<>\"')\]]+")

# Tests replace these two; nothing else does.
TRANSPORT: Optional[httpx.AsyncBaseTransport] = None


class WebError(Exception):
    """Written for the model: what went wrong and what to do."""


@dataclass
class Result:
    title: str
    url: str
    snippet: str


def urls_in(text: str) -> List[str]:
    return [url.rstrip(".,;:!?") for url in URL_PATTERN.findall(text)]


@dataclass
class Found:
    provider: str
    results: List[Result]
    backup_reason: str = ""  # why the backup answered; empty when Tavily did

    def header(self) -> str:
        """One line for the User and the module: who answered, and why the backup if it did."""
        if not self.backup_reason:
            return f"[search answered by {self.provider}]"
        return f"[search answered by {self.provider} (backup) — {TAVILY}: {self.backup_reason}]"


def _snippet(text: Any) -> str:
    return " ".join(str(text or "").split())[:SNIPPET_CHARS]


async def _tavily(query: str, key: str) -> List[Result]:
    try:
        async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_SECONDS, transport=TRANSPORT) as http:
            resp = await http.post(TAVILY_URL, json={"query": query, "max_results": 5},
                                   headers={"Authorization": f"Bearer {key}"})
    except httpx.TimeoutException:
        raise WebError(f"timed out after {SEARCH_TIMEOUT_SECONDS:.0f} s") from None
    except httpx.HTTPError as exc:
        raise WebError(f"unreachable ({type(exc).__name__})") from None
    if resp.status_code in (401, 403):
        raise WebError(f"key rejected (HTTP {resp.status_code}) — check {KEY_VARIABLE}")
    if resp.status_code == 429:
        raise WebError("rate-limited (HTTP 429)")
    if resp.status_code in (432, 433):
        raise WebError(f"plan allowance used up (HTTP {resp.status_code})")
    if resp.is_error:
        raise WebError(f"HTTP {resp.status_code}")
    try:
        return [Result(str(r.get("title") or ""), str(r.get("url") or ""), _snippet(r.get("content")))
                for r in (resp.json().get("results") or [])[:5] if r.get("url")]
    except (ValueError, AttributeError, TypeError):
        raise WebError("unreadable reply") from None


def ddgs_text(query: str) -> List[Dict[str, Any]]:
    """Blocking. The library is imported here so the app starts without paying for it."""
    from ddgs import DDGS

    return DDGS(timeout=int(SEARCH_TIMEOUT_SECONDS)).text(query, max_results=5)


async def _backup(query: str) -> List[Result]:
    try:
        rows = await asyncio.wait_for(asyncio.to_thread(ddgs_text, query), SEARCH_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        raise WebError(f"timed out after {SEARCH_TIMEOUT_SECONDS:.0f} s") from None
    except Exception as exc:  # noqa: BLE001 - the library raises its own types; the name is enough
        raise WebError(f"{type(exc).__name__}: {exc}"[:160]) from None
    try:
        return [Result(str(r.get("title") or ""), str(r.get("href") or ""), _snippet(r.get("body")))
                for r in rows[:5] if r.get("href")]
    except (AttributeError, TypeError):
        raise WebError("unreadable reply") from None


async def search(query: str) -> Found:
    """Tavily when its key is set; DuckDuckGo when Tavily is missing or fails for any reason."""
    key = os.environ.get(KEY_VARIABLE)
    if key:
        try:
            return Found(TAVILY, await _tavily(query, key))
        except WebError as error:
            reason = str(error)
    else:
        reason = f"{KEY_VARIABLE} is not set"
    try:
        return Found(BACKUP, await _backup(query), reason)
    except WebError as error:
        raise WebError(f"web search failed. {TAVILY}: {reason}. {BACKUP}: {error}.") from None


def providers_line() -> str:
    if os.environ.get(KEY_VARIABLE):
        return f"uplink {TAVILY} + {BACKUP} backup"
    return f"uplink {BACKUP} only — set {KEY_VARIABLE} for {TAVILY}"


def format_results(results: List[Result]) -> str:
    if not results:
        return "No results."
    return "\n\n".join(f"[{i}] {r.title}\n{r.url}\n{r.snippet}" for i, r in enumerate(results, 1))


# --- fetch -------------------------------------------------------------------

def _private(address: str) -> bool:
    """Anything that is not a public internet address (this also covers carrier-grade NAT)."""
    ip = ipaddress.ip_address(address)
    return not ip.is_global or ip.is_multicast


async def resolve(host: str) -> List[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def local_name(url: str) -> Optional[str]:
    """Why this address may not be fetched, judged from its text alone; None if it may."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return "that is not a valid web address."
    if parts.scheme not in ("http", "https"):
        return "only http and https addresses can be fetched."
    if not host:
        return "that is not a complete web address."
    if host == "localhost" or host.endswith((".local", ".localhost", ".internal")):
        return "that address is on this machine or the local network, which is off limits."
    try:
        if _private(host):
            return "that address is on this machine or the local network, which is off limits."
    except ValueError:
        pass  # a name, not an IP literal: checked again after it is resolved
    return None


async def _check_hop(url: str) -> None:
    problem = local_name(url)
    if problem:
        raise WebError(problem)
    host = urlsplit(url).hostname or ""
    try:
        addresses = await resolve(host)
    except (OSError, UnicodeError):
        raise WebError("that host name could not be found.") from None
    if any(_private(address) for address in addresses):
        raise WebError("that address is on this machine or the local network, which is off limits.")


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg", "head", "nav", "footer", "aside",
            "form", "button", "iframe", "select", "canvas"}
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "main", "pre", "blockquote",
             "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6", "header", "dt", "dd"}
    FOCUS = {"main", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._focus = 0
        self.everything: List[str] = []
        self.focused: List[str] = []

    def _emit(self, text: str) -> None:
        self.everything.append(text)
        if self._focus:
            self.focused.append(text)

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag in self.FOCUS:
            self._focus += 1
        if tag in self.BLOCK:
            self._emit("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag in self.BLOCK:
            self._emit("\n")
        if tag in self.FOCUS and self._focus:
            self._focus -= 1

    def handle_data(self, data):
        if not self._skip:
            self._emit(data)


def _tidy(pieces: List[str]) -> str:
    lines = [" ".join(line.split()) for line in "".join(pieces).split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_text(html: str) -> str:
    """Readable text of a page: the main or article part if it has one, else everything visible."""
    parser = _TextExtractor()
    parser.feed(html)
    focused = _tidy(parser.focused)
    return focused if len(focused) >= 200 else _tidy(parser.everything)


async def _download(url: str) -> str:
    async with httpx.AsyncClient(timeout=10.0, transport=TRANSPORT, follow_redirects=False) as http:
        for _ in range(FETCH_MAX_REDIRECTS + 1):
            await _check_hop(url)
            async with http.stream("GET", url, headers={"User-Agent": "ares-fetch/2"}) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers.get("location", ""))
                    continue
                if resp.is_error:
                    raise WebError(f"the page returned HTTP {resp.status_code}.")
                kind = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if kind and not (kind.startswith("text/") or kind in ("application/xhtml+xml",
                                                                         "application/json")):
                    raise WebError(f"that address is not a page of text (it is {kind}).")
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) >= FETCH_MAX_BYTES:
                        break
                text = bytes(body[:FETCH_MAX_BYTES]).decode(resp.encoding or "utf-8", errors="replace")
                return extract_text(text) if "html" in kind or not kind else text.strip()
        raise WebError("the page redirected too many times.")


async def fetch(url: str) -> str:
    try:
        text = await asyncio.wait_for(_download(url), FETCH_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        raise WebError(f"the page took longer than {FETCH_DEADLINE_SECONDS:g} s.") from None
    except (httpx.HTTPError, httpx.InvalidURL, UnicodeError, ValueError) as exc:
        raise WebError(f"the page could not be fetched ({type(exc).__name__}).") from None
    if not text:
        raise WebError("no readable text; the page is probably JavaScript-rendered.")
    return text
