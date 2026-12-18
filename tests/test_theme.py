"""The panel takes its colours from the desktop's Omarchy theme as Omarchy's own shell reads them."""

from wingsuit.theme import _gtk_animates, load_font, read_theme

NORD = """mode = "dark"
accent = "#81a1c1"
muted = "#4c566a"
background = "#2e3440"
foreground = "#d8dee9"
red = "#bf616a"
yellow = "#ebcb8b"
green = "#a3be8c"
"""


def test_the_palette_and_the_popups_surface_come_from_the_theme():
    shell = '[bar]\nbackground = "#000000"\n\n[popups]\nbackground = "#222730"\nborder = "hyprland.active-border"\n'
    theme = read_theme(colours=NORD, shell=shell, radius=0)
    assert theme.background == (0x22, 0x27, 0x30) and theme.text == (0xD8, 0xDE, 0xE9)
    assert theme.border == theme.accent == (0x81, 0xA1, 0xC1)
    assert (theme.urgent, theme.warning, theme.success) == ((0xBF, 0x61, 0x6A), (0xEB, 0xCB, 0x8B), (0xA3, 0xBE, 0x8C))


def test_a_base16_theme_without_names_falls_back_to_its_numbers():
    theme = read_theme(colours='color0 = "#101010"\ncolor1 = "#aa0000"\ncolor4 = "#0000aa"\ncolor7 = "#eeeeee"', shell="", radius=4)
    assert (theme.background, theme.urgent, theme.accent, theme.text) == (
        (16, 16, 16),
        (170, 0, 0),
        (0, 0, 170),
        (238, 238, 238),
    )
    assert theme.radius == 4


def test_the_bundled_type_is_proportional_and_takes_the_weight_asked_for():
    regular, medium = load_font(17), load_font(17, weight=520)
    assert 0 < regular.getlength("i") < regular.getlength("M")
    assert regular.getlength("Open the terminal") < medium.getlength("Open the terminal")


def test_gtk_settings_can_turn_the_motion_off(tmp_path):
    settings = tmp_path / "settings.ini"
    settings.write_text("[Settings]\ngtk-enable-animations=false\n")
    assert not _gtk_animates((tmp_path / "missing.ini", settings))
    settings.write_text("[Settings]\ngtk-enable-animations=1\n")
    assert _gtk_animates((settings,))
