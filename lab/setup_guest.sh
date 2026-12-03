#!/bin/bash
set -euo pipefail
echo "===== Ubuntu release ====="
cat /etc/os-release
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y xfce4 xfce4-terminal lightdm dbus-x11 fonts-dejavu-core
sudo systemctl set-default graphical.target || true
sudo systemctl enable lightdm || true

if [ ! -x "$HOME/anaconda3/bin/python" ]; then
  bash /tmp/Anaconda3-2020.07-Linux-x86_64.sh -b -p "$HOME/anaconda3"
fi
# shellcheck disable=SC1091
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate base
python -m pip install -U pip
python -m pip install "numpy==1.18.5" "tensorflow==2.3.1" "keras==2.4.3" "h5py==2.10.0" "matplotlib==3.3.4"
echo "===== pip list (key packages) ====="
python -m pip list | grep -Ei "tensorflow|keras|h5py|numpy|matplotlib" || true
echo "SETUP_OK"
