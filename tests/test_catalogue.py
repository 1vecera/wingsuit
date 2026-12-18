"""Programs come from desktop entries with the user's defaults; file names fold to the same words."""

from wingsuit.catalogue import FileIndex, fold, load_apps, stem_words


def write_entry(folder, name, body):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.desktop").write_text("[Desktop Entry]\nType=Application\n" + body)


def test_reads_entries_defaults_and_the_preferred_terminal(tmp_path):
    system, user, config = tmp_path / "usr/applications", tmp_path / "home/applications", tmp_path / "config"
    write_entry(system, "foot", "Name=Foot\nGenericName=Terminal\nExec=foot\nCategories=TerminalEmulator;\n")
    write_entry(system, "ghostty", "Name=Ghostty\nExec=ghostty\nCategories=TerminalEmulator;\n")
    write_entry(system, "chromium", "Name=Chromium\nExec=chromium %U\nCategories=WebBrowser;\n")
    write_entry(system, "hidden", "Name=Hidden\nExec=x\nNoDisplay=true\n")
    write_entry(user, "chromium", "Name=Chromium\nExec=chromium --flag %U\nCategories=WebBrowser;\n")
    config.mkdir()
    (config / "mimeapps.list").write_text("[Default Applications]\nx-scheme-handler/https=chromium.desktop\n")
    (config / "xdg-terminals.list").write_text("# preferred\nghostty.desktop\n")
    apps = load_apps(data_dirs=[str(tmp_path / "home"), str(tmp_path / "usr")], config_dirs=[str(config)], terminal="foot -e")
    assert sorted(apps.all) == ["chromium", "foot", "ghostty"]
    assert apps.all["chromium"].command_for("https://a.cz") == "chromium --flag https://a.cz", "the user's entry wins"
    assert apps.default("x-terminal").id == "ghostty", "the preferred terminal"
    assert apps.default("x-scheme-handler/https").id == "chromium"
    assert apps.all["foot"].generic == "Terminal"


def test_a_browser_command_finds_the_browser_not_a_web_app_that_runs_the_same_program(tmp_path):
    folder = tmp_path / "usr/applications"
    chat = 'Name=Team Chat\nExec=/usr/bin/google-chrome-stable "--profile-directory=Profile 1" --app=https://chat.example.com/\n'
    write_entry(folder, "chrome-chat-Profile_1", chat)
    write_entry(folder, "google-chrome", "Name=Google Chrome\nExec=/usr/bin/google-chrome-stable %U\n")
    write_entry(folder, "chrome-default", "Name=Chrome Default\nExec=google-chrome-stable --profile-directory=Default %U\n")
    write_entry(folder, "only-app", "Name=Only App\nExec=brave --app=https://a.cz\n")
    apps = load_apps(data_dirs=[str(tmp_path / "usr")], config_dirs=[], terminal="foot -e")
    assert apps.of_command(["google-chrome-stable", "--profile-directory=Profile 1"]).id == "google-chrome"
    assert apps.of_command(["/usr/bin/google-chrome-stable"]).id == "google-chrome"
    assert apps.of_command(["google-chrome-stable", "--profile-directory=Default"]).id == "chrome-default", "the same words"
    assert apps.of_command(["brave", "--profile-directory=Default"]) is None, "a web app is not the browser"
    assert apps.of_command(["nothing"]) is None


def test_file_names_fold_to_the_same_stems():
    assert stem_words("Terminálu") == stem_words("terminál") == ("terminal",)
    assert stem_words("kalkulačku") == stem_words("Kalkulačka")
    assert fold("Faktura_2026-118.pdf") == "faktura 2026 118 pdf"


def test_a_file_is_found_by_the_words_of_its_name(tmp_path):
    (tmp_path / "Faktura listopad.pdf").write_text("x")
    (tmp_path / "notes").mkdir()
    index = FileIndex(roots=[tmp_path])
    index.start()
    index.ready.wait(5)
    assert [path.name for path in index.find("faktury listopad")] == ["Faktura listopad.pdf"]
