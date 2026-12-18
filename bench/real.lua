-- The stage's Hyprland made like an Omarchy desktop: one 3840x2400 output at scale 2, Omarchy's environment, look,
-- input and window rules, the current theme and the user's own input and look overrides, all read from Omarchy's defaults
-- and ~/.config/hypr, never written. Left out on purpose: autostart (the shell, services, the browser prewarm),
-- bindings and gestures, which start the user's own programs and services, and the monitor plan of the real outputs.
dofile((os.getenv("OMARCHY_PATH") or "/usr/share/omarchy") .. "/default/hypr/bootstrap.lua")
require("default.hypr.helpers")
require("default.hypr.envs")
require("default.hypr.looknfeel")
require("default.hypr.input")
require("default.hypr.windows")
require("default.hypr.require_optional").module("omarchy.current.theme.hyprland")
require("hypr.input")
require("hypr.looknfeel")

-- REAL_SCALE=1 makes the same desktop at 1920x1200 and scale 1, to tell what the scale alone changes.
local scale = tonumber(os.getenv("REAL_SCALE") or "2")
hl.monitor({ output = "", mode = string.format("%dx%d@60", 1920 * scale, 1200 * scale), position = "0x0", scale = scale })
hl.env("GDK_SCALE", tostring(scale))
hl.config({ misc = { disable_hyprland_logo = true, disable_splash_rendering = true, disable_watchdog_warning = true } })
