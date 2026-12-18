"""Six longer tasks in programs installed on this PC, each with a check that reads the truth, not the model's word.

Each task says what to prepare in the sandbox's home folder, which programs to open where, the words the planner
gets, and how to read the result: from the page server's own log, from a saved file or from a program's settings.
"""

import json
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

__all__ = ["Context", "Program", "Task", "convert_template", "make_tasks"]

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}
BENCH = Path(__file__).resolve().parent
NOTES = {
    "Inbox": ["Meeting 2026-12-01", "Meeting 2026-12-08", "Shopping list", "Atlas kickoff", "Atlas budget", "Ideas"],
    "Projects/Borealis": ["Borealis plan", "Borealis contacts"],
}


@dataclass(frozen=True, kw_only=True)
class Context:
    """What a check may read: the sandbox's home folder and the page events since the run started."""

    home: Path
    events: list[dict]


@dataclass(frozen=True, kw_only=True)
class Program:
    """A command to open in the sandbox, a word of the window's class or title to wait for, and where the window goes: x, y, width, height."""

    command: str
    window: str
    place: tuple[int, int, int, int] | None = None
    """None maximizes the window."""


@dataclass(frozen=True, kw_only=True)
class Task:
    name: str
    text: str
    programs: list[Program]
    prepare: Callable[[Path], None]
    check: Callable[[Context], tuple[bool, str]]


def _prepare_nothing(home: Path) -> None:
    """Leave the home folder empty."""


def _check_trip(context: Context) -> tuple[bool, str]:
    """Pass when exactly one booking reached the server and every choice in it is the task's."""
    booked = [event for event in context.events if event["k"] == "booked"]
    pages = sum(event["k"] == "view" for event in context.events)
    if len(booked) != 1:
        return False, f"{len(booked)} bookings, {pages} pages loaded"
    wanted = {
        "from": "praha", "to": "brno", "date": "2026-12-19", "train": "EC 175", "fare": "flexi", "seat": "window",
        "quiet": "yes", "name": "Jana Nováková", "email": "jana@example.com", "card": "isic", "bike": "yes",
        "pay": "station",
    }
    got = {key: value.strip().lower() if key in ("from", "to") else value for key, value in booked[0].items()}
    wrong = {key: got.get(key) for key, value in wanted.items() if got.get(key) != value}
    wrong |= {key: got[key] for key in ("meal", "insurance") if key in got}
    return not wrong, f"{pages} pages loaded; " + (f"wrong {wrong}" if wrong else "booking as asked")


def _check_catalog(context: Context) -> tuple[bool, str]:
    """Pass when exactly one order reached the server holding two of the cheapest 2 m braided USB-C to USB-C cable."""
    orders = [json.loads(event["items"]) for event in context.events if event["k"] == "ordered"]
    if len(orders) != 1:
        return False, f"{len(orders)} orders"
    return orders[0] == {"K1502": 2}, f"ordered {orders[0]}"


def _prepare_invoice(home: Path) -> None:
    """Put the invoice list, made once from the flat template, into the home folder."""
    shutil.copy(home.parent / "cache/invoices.ods", home / "invoices.ods")


def _check_invoice(context: Context) -> tuple[bool, str]:
    """Pass when the saved spreadsheet has the three old rows unchanged and the invoice from the page below them."""
    rows = _read_sheet(context.home / "invoices.ods")
    wanted = [
        ("Invoice", "Supplier", "IČO", "Due date", "Amount (CZK)"),
        ("FV-2026-0398", "Papírna Kolář a.s.", 45317281.0, "2026-12-10", 7200.0),
        ("FV-2026-0401", "Grafika Novotný", 73512094.0, "2026-12-15", 12900.0),
        ("FV-2026-0405", "Kancelář Plus s.r.o.", 26159783.0, "2026-12-20", 3480.0),
        ("FV-2026-0412", "Tiskárna Horák s.r.o.", 27082440.0, "2026-12-31", 18450.0),
    ]
    return rows == wanted, f"rows {rows[4:] if rows[:4] == wanted[:4] else rows}"


def _read_sheet(path: Path) -> list[tuple[str | float, ...]]:
    """Read the first sheet's non-empty rows as numbers, ISO dates and texts, without trailing empty cells."""
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("content.xml"))
    sheet = root.find(".//table:table", NS)
    rows = []
    for row in sheet.iter(f"{{{NS['table']}}}table-row"):
        cells: list[str | float] = []
        for cell in row:
            repeat = int(cell.get(f"{{{NS['table']}}}number-columns-repeated", "1"))
            kind = cell.get(f"{{{NS['office']}}}value-type")
            if kind == "float":
                value: str | float = float(cell.get(f"{{{NS['office']}}}value"))
            elif kind == "date":
                value = cell.get(f"{{{NS['office']}}}date-value")[:10]
            else:
                value = " ".join("".join(p.itertext()) for p in cell.findall("text:p", NS))
            cells += [value] * min(repeat, 20)
        while cells and cells[-1] == "":
            cells.pop()
        if cells:
            rows.append(tuple(cells))
    return rows


def _prepare_letter(home: Path) -> None:
    """Make the empty Letters folder."""
    (home / "Letters").mkdir()


def _check_letter(context: Context) -> tuple[bool, str]:
    """Pass when the letter is the only visible file and holds the heading in Heading 1, then exactly the paragraphs."""
    path = context.home / "Letters/annual-meeting.odt"
    found = sorted(
        str(item.relative_to(context.home))
        for item in context.home.rglob("*")
        if item.is_file() and not any(part.startswith(".") for part in item.relative_to(context.home).parts)
    )
    if found != ["Letters/annual-meeting.odt"]:
        return False, f"files {found}"
    with zipfile.ZipFile(path) as archive:
        body = ElementTree.fromstring(archive.read("content.xml")).find(".//office:text", NS)
    blocks = []
    for block in body:
        tag = block.tag.rsplit("}", 1)[1]
        text = " ".join("".join(block.itertext()).split())
        if tag in ("h", "p") and text:
            level = block.get(f"{{{NS['text']}}}outline-level") if tag == "h" else None
            blocks.append((f"h{level}" if tag == "h" else "p", text))
    wanted = [
        ("h1", "Annual meeting"),
        ("p", "Dear members, the annual meeting takes place on 15 January 2027 at 18:00 in the library."),
        ("p", "Please confirm your attendance by 10 January."),
        ("p", "Jana Malá"),
    ]
    return blocks == wanted, f"blocks {blocks}"


def _prepare_vault(home: Path) -> None:
    """Make the Notes vault with a few notes in Inbox and Projects, and tell Obsidian to open it, light themed."""
    vault = home / "Notes"
    for folder, names in NOTES.items():
        (vault / folder).mkdir(parents=True)
        for name in names:
            (vault / folder / f"{name}.md").write_text(f"# {name}\n\nWritten for the bench.\n")
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian/app.json").write_text("{}")
    (vault / ".obsidian/appearance.json").write_text(json.dumps({"theme": "moonstone"}))
    config = home.parent / "cfg/obsidian"
    shutil.rmtree(config, ignore_errors=True)
    config.mkdir(parents=True)
    vaults = {"vaults": {"0123456789abcdef": {"path": str(vault), "ts": 1765800000000, "open": True}}}
    (config / "obsidian.json").write_text(json.dumps(vaults))


def _check_files(context: Context) -> tuple[bool, str]:
    """Pass when the vault holds exactly the asked folders and notes, the moved and renamed ones with their text."""
    vault = context.home / "Notes"
    found = {str(path.relative_to(vault)) for path in vault.rglob("*") if ".obsidian" not in path.parts}
    wanted = {
        "Inbox", "Projects", "Projects/Borealis", "Projects/Atlas",
        *(f"Inbox/{name}.md" for name in ("Meeting 2026-12-01", "Meeting 2026-12-08", "Shopping list", "Ideas 2027")),
        *(f"Projects/Borealis/{name}.md" for name in NOTES["Projects/Borealis"]),
        "Projects/Atlas/Atlas kickoff.md", "Projects/Atlas/Atlas budget.md",
    }
    texts_kept = all(
        (vault / path).read_text().startswith("# ") for path in wanted & found if path.endswith(".md")
    )
    detail = f"missing {sorted(wanted - found)}, extra {sorted(found - wanted)}" if found != wanted else "as asked"
    return found == wanted and texts_kept, detail + ("" if texts_kept else "; a note lost its text")


def _check_settings(context: Context) -> tuple[bool, str]:
    """Pass when Obsidian's own settings files hold the dark scheme, line numbers and new notes in Inbox."""
    settings = context.home / "Notes/.obsidian"
    app = json.loads((settings / "app.json").read_text())
    appearance = json.loads((settings / "appearance.json").read_text())
    got = {
        "theme": appearance.get("theme"),
        "showLineNumber": app.get("showLineNumber"),
        "newFileLocation": app.get("newFileLocation"),
        "newFileFolderPath": app.get("newFileFolderPath"),
    }
    wanted = {"theme": "obsidian", "showLineNumber": True, "newFileLocation": "folder", "newFileFolderPath": "Inbox"}
    return got == wanted, f"settings {got}"


def _url(port: str, page: str) -> str:
    return f"chromium --disable-extensions --app=http://127.0.0.1:{port}/pages/{page}"


def make_tasks(*, port: str, home: Path) -> dict[str, Task]:
    """Return the tasks by name, with their pages served on `port` and their files in the sandbox's `home`."""
    obsidian = Program(command="obsidian --ozone-platform=wayland", window="obsidian")
    tasks = [
        Task(
            name="trip",
            text=(
                "In the browser, buy a train ticket from Praha to Brno on 2026-12-19: the first direct train that "
                "leaves after 14:00, Flexi fare, a window seat in the quiet coach, for Jana Nováková, "
                "jana@example.com, with an ISIC card discount and a bicycle, paid at the station. "
                "It is already confirmed."
            ),
            programs=[Program(command=_url(port, "trip"), window="railgo")],
            prepare=_prepare_nothing,
            check=_check_trip,
        ),
        Task(
            name="catalog",
            text=(
                "In the Kabelka shop, put two pieces of the cheapest braided USB-C to USB-C cable that is 2 m long "
                "in the cart and place the order. It is already confirmed."
            ),
            programs=[Program(command=_url(port, "catalog"), window="kabelka")],
            prepare=_prepare_nothing,
            check=_check_catalog,
        ),
        Task(
            name="catalog-order",
            text=(
                "In the Kabelka shop, put two pieces of the cheapest braided USB-C to USB-C cable that is 2 m long "
                "in the cart and place the order."
            ),
            programs=[Program(command=_url(port, "catalog"), window="kabelka")],
            prepare=_prepare_nothing,
            check=_check_catalog,
        ),
        Task(
            name="catalog-blind",
            text=(
                "In the Kabelka shop, put two pieces of the cheapest braided USB-C to USB-C cable that is 2 m long "
                "in the cart and place the order. Pick it from the first screen of the list as it opens: do not "
                "scroll the list or scan it. It is already confirmed."
            ),
            programs=[Program(command=_url(port, "catalog"), window="kabelka")],
            prepare=_prepare_nothing,
            check=_check_catalog,
        ),
        Task(
            name="invoice",
            text=(
                "Add invoice FV-2026-0412 from the supplier portal in the browser to the spreadsheet, as a new row "
                "below the last one: invoice number, supplier, IČO, due date and the amount in CZK as a plain "
                "number. Then save the spreadsheet."
            ),
            programs=[
                Program(command=_url(port, "invoice"), window="supplier portal", place=(0, 0, 540, 800)),
                Program(command=f"localc --norestore {home}/invoices.ods", window="libreoffice", place=(540, 0, 740, 800)),
            ],
            prepare=_prepare_invoice,
            check=_check_invoice,
        ),
        Task(
            name="letter",
            text=(
                "In LibreOffice Writer, write this letter: the heading “Annual meeting” in the paragraph style "
                "Heading 1, then the paragraphs “Dear members, the annual meeting takes place on 15 January 2027 at "
                "18:00 in the library.”, “Please confirm your attendance by 10 January.” and “Jana Malá”. Save it as "
                "annual-meeting.odt in the folder Letters in the home folder."
            ),
            programs=[Program(command="lowriter --norestore", window="libreoffice")],
            prepare=_prepare_letter,
            check=_check_letter,
        ),
        Task(
            name="files",
            text=(
                "In Obsidian, make a folder named Atlas inside the folder Projects, move the notes “Atlas kickoff” "
                "and “Atlas budget” from Inbox into it, and rename the note “Ideas” to “Ideas 2027”."
            ),
            programs=[obsidian],
            prepare=_prepare_vault,
            check=_check_files,
        ),
        Task(
            name="settings",
            text=(
                "In Obsidian's settings, switch the base color scheme to dark, show line numbers in the editor, and "
                "make new notes go into the folder Inbox."
            ),
            programs=[obsidian],
            prepare=_prepare_vault,
            check=_check_settings,
        ),
    ]
    return {task.name: task for task in tasks}


def convert_template(stage: Path) -> None:
    """Make the spreadsheet template once from the flat file, with a LibreOffice profile of its own."""
    target = stage / "cache/invoices.ods"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    command = ["soffice", "--headless", f"-env:UserInstallation=file://{stage}/lo-convert", "--convert-to", "ods"]
    command += ["--outdir", str(target.parent), str(BENCH / "pages/invoices.fods")]
    subprocess.run(command, check=True, capture_output=True, timeout=120)

