#!/usr/bin/env bash
# Private offscreen stage: headless sway -> "host" Hyprland -> agentdesk. Own runtime dir, bus and config.
set -u
export XDG_RUNTIME_DIR=${STAGE:-/tmp/sdrt}
mkdir -p $XDG_RUNTIME_DIR/cfg $XDG_RUNTIME_DIR/data $XDG_RUNTIME_DIR/state; chmod 700 $XDG_RUNTIME_DIR
unset WAYLAND_DISPLAY DISPLAY HYPRLAND_INSTANCE_SIGNATURE SWAYSOCK AT_SPI_BUS_ADDRESS HC_TERMINAL_ID
export XDG_CONFIG_HOME=$XDG_RUNTIME_DIR/cfg XDG_DATA_HOME=$XDG_RUNTIME_DIR/data XDG_STATE_HOME=$XDG_RUNTIME_DIR/state
export WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=${WLR_RENDERER:-gles2} WLR_RENDER_DRM_DEVICE=/dev/dri/renderD129
mkdir -p ${STAGE:-/tmp/sdrt}
# STAGE_OUTPUT sets the size of sway's output; STAGE_BORDERLESS=1 lets the one window fill it, as a monitor would.
printf 'output HEADLESS-1 resolution %s\nxwayland disable\n' "${STAGE_OUTPUT:-1920x1200}" > $XDG_RUNTIME_DIR/sway.conf
[ -n "${STAGE_BORDERLESS:-}" ] && printf 'default_border none\n' >> $XDG_RUNTIME_DIR/sway.conf
# No desktop portal on the stage: xdg-desktop-portal-hyprland crashes there and each crash raises a notice on the real desktop.
for s in org.freedesktop.portal.Desktop org.freedesktop.impl.portal.desktop.hyprland org.freedesktop.impl.portal.desktop.gtk; do for d in $XDG_RUNTIME_DIR/dbus-1/services $XDG_DATA_HOME/dbus-1/services; do mkdir -p $d; printf "[D-BUS Service]\nName=%s\nExec=/usr/bin/false\n" $s > $d/$s.service; done; done
exec dbus-run-session -- sway -c $XDG_RUNTIME_DIR/sway.conf
