# Source this before running anything in this repository:  source env.sh
# Everything stays on the physical disk of the repository (no /data, no home, no /tmp).
LWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LWM_ROOT
# The same files are /mnt/disk1/hanqim2/... on server01 and /mnt/disk1_from_server1/hanqim2/... on server02/03.
# LWM_HOST is "s1" on server01 and "s3" elsewhere; everything path-dependent below follows it.
LWM_BASE="$(dirname "$LWM_ROOT")"
if [ "$LWM_BASE" = /mnt/disk1/hanqim2 ]; then LWM_HOST=s1; else LWM_HOST=s3; fi
export LWM_BASE LWM_HOST
# server03's system Python is 3.12; envs/lwam_sim_s3 is the same site-packages on the 3.11 of envs/lwam_py311.
if [ "$LWM_HOST" = s1 ]; then _py="$LWM_BASE/envs/lwam_sim/bin/python"; else _py="$LWM_BASE/envs/lwam_sim_s3/bin/python"; fi
export LWM_PY="${LWM_PY:-$_py}"
export LWM_MODELS="${LWM_MODELS:-$LWM_ROOT/models}"
# LWM_LIBERO=plus puts LIBERO-Plus (same package name and API) on the path in place of LIBERO, with its own config
# directory, and points wand at the ImageMagick of envs/lwam_magick.
if [ "${LWM_LIBERO:-}" = plus ]; then
  LWM_LIBERO_DIR="$LWM_ROOT/ext/LIBERO-plus"
  export LIBERO_CONFIG_PATH="$LWM_ROOT/ext/libero_plus_config_$LWM_HOST"
  export MAGICK_HOME="$LWM_BASE/envs/lwam_magick"
  export LD_LIBRARY_PATH="$MAGICK_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  LWM_LIBERO_DIR="$LWM_ROOT/ext/LIBERO"
  export LIBERO_CONFIG_PATH="$LWM_ROOT/ext/libero_config_$LWM_HOST"
fi
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]; then    # LIBERO's config holds absolute paths: one directory per host
  mkdir -p "$LIBERO_CONFIG_PATH"
  { echo "benchmark_root: $LWM_LIBERO_DIR/libero/libero"; echo "bddl_files: $LWM_LIBERO_DIR/libero/libero/bddl_files"
    echo "init_states: $LWM_LIBERO_DIR/libero/libero/init_files"; echo "datasets: $LWM_LIBERO_DIR/datasets"
    echo "assets: $LWM_LIBERO_DIR/libero/libero/assets"; } > "$LIBERO_CONFIG_PATH/config.yaml"
fi
export PYTHONPATH="$LWM_ROOT:$LWM_ROOT/ext/LoopedWAM/src:$LWM_LIBERO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$LWM_BASE/.cache/huggingface" PIP_CACHE_DIR="$LWM_BASE/.cache/pip"
export OPENSSL_CONF=/usr/lib/ssl/openssl.cnf SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/etc/ssl/certs
export TMPDIR="$LWM_ROOT/tmp" MPLCONFIGDIR="$LWM_ROOT/tmp/mpl" NUMBA_CACHE_DIR="$LWM_ROOT/tmp/numba_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
# server01 has no NVIDIA EGL: MuJoCo renders in software through OSMesa. Its libLLVM needs the newer libstdc++
# of the same conda env loaded first, hence LD_PRELOAD. server03 has EGL (default there); LWM_GL overrides.
# With EGL the GPU that renders is MUJOCO_EGL_DEVICE_ID; lwm.libero_eval sets it to the card of --gpus.
if [ "$LWM_HOST" = s1 ]; then _gl=osmesa; else _gl=egl; fi
if [ "${LWM_GL:-$_gl}" = osmesa ]; then
  OSMESA_ENV="$LWM_BASE/envs/lwam_osmesa"
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
  export LD_PRELOAD="$OSMESA_ENV/lib/libstdc++.so.6" LD_LIBRARY_PATH="$OSMESA_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
