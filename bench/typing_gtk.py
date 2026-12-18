"""A GTK 4 window that prints the text of its entry and text view as JSON on every change."""

import json

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk


def show(app):
    """Open the window, with the text view focused."""
    entry, view = Gtk.Entry(), Gtk.TextView(vexpand=True)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    box.append(entry)
    box.append(view)
    text = view.get_buffer()

    def report(*_):
        content = text.get_text(text.get_start_iter(), text.get_end_iter(), True)
        print(json.dumps({"text": content, "field": entry.get_text()}), flush=True)

    entry.connect("changed", report)
    entry.connect("activate", lambda _: print(json.dumps({"submit": entry.get_text()}), flush=True))
    text.connect("changed", report)
    window = Gtk.ApplicationWindow(application=app, child=box)
    window.fullscreen()
    window.present()
    view.grab_focus()
    print(json.dumps({"ready": "1"}), flush=True)


application = Gtk.Application(application_id="dev.wingsuit.typing")
application.connect("activate", show)
application.run()
