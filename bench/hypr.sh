# Source after env.sh: point at the private host Hyprland.
export HYPRLAND_INSTANCE_SIGNATURE=$(hyprctl -j instances | python3 -c "import json,sys;print([i['instance'] for i in json.load(sys.stdin) if i['wl_socket']=='wayland-2'][0])") WAYLAND_DISPLAY=wayland-2
