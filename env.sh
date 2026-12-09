# Source this before running anything in this repository:  source env.sh
# Everything stays on the physical disk of the repository (no /data, no home, no /tmp).
LWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LWM_ROOT
export LWM_PY="${LWM_PY:-/mnt/disk1/hanqim2/envs/lwam_sim/bin/python}"
export LWM_MODELS="${LWM_MODELS:-$LWM_ROOT/models}"
export PYTHONPATH="$LWM_ROOT:$LWM_ROOT/ext/LoopedWAM/src:$LWM_ROOT/ext/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$LWM_ROOT/ext/libero_config"
export HF_HOME=/mnt/disk1/hanqim2/.cache/huggingface PIP_CACHE_DIR=/mnt/disk1/hanqim2/.cache/pip
export OPENSSL_CONF=/usr/lib/ssl/openssl.cnf SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/etc/ssl/certs
export TMPDIR="$LWM_ROOT/tmp" MPLCONFIGDIR="$LWM_ROOT/tmp/mpl" NUMBA_CACHE_DIR="$LWM_ROOT/tmp/numba_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
# server01 has no NVIDIA EGL: MuJoCo renders in software through OSMesa. Its libLLVM needs the newer libstdc++
# of the same conda env loaded first, hence LD_PRELOAD. On a machine with EGL set LWM_GL=egl before sourcing.
if [ "${LWM_GL:-osmesa}" = osmesa ]; then
  OSMESA_ENV=/mnt/disk1/hanqim2/envs/lwam_osmesa
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
  export LD_PRELOAD="$OSMESA_ENV/lib/libstdc++.so.6" LD_LIBRARY_PATH="$OSMESA_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
