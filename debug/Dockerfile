# Jupyter + SSH 调试镜像，包含 Torsional Diffusion 推理依赖
FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN sed -i 's@//.*archive.ubuntu.com@//mirrors.ustc.edu.cn@g' /etc/apt/sources.list && \
    sed -i 's@//.*security.ubuntu.com@//mirrors.ustc.edu.cn@g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server supervisor ca-certificates curl wget bzip2 tzdata \
    git vim nano htop tmux tree zip unzip net-tools iputils-ping \
 && rm -rf /var/lib/apt/lists/*

ENV CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:$PATH

RUN wget https://mirrors.ustc.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    /bin/bash /tmp/miniconda.sh -b -p "$CONDA_DIR" && \
    rm /tmp/miniconda.sh && \
    "$CONDA_DIR/bin/conda" config --system --set show_channel_urls true && \
    "$CONDA_DIR/bin/conda" config --system --prepend channels https://mirrors.ustc.edu.cn/anaconda/pkgs/free/ && \
    "$CONDA_DIR/bin/conda" config --system --prepend channels https://mirrors.ustc.edu.cn/anaconda/pkgs/main/ && \
    "$CONDA_DIR/bin/conda" config --system --set channel_priority strict && \
    "$CONDA_DIR/bin/conda" config --system --remove channels defaults && \
    "$CONDA_DIR/bin/conda" install -y python=3.10 jupyter jupyterlab && \
    "$CONDA_DIR/bin/conda" clean -afy

# Torsional Diffusion 依赖
RUN $CONDA_DIR/bin/python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.7.1+cu128'

RUN $CONDA_DIR/bin/python -m pip install --no-cache-dir \
    --index-url https://mirrors.ustc.edu.cn/pypi/simple \
    'numpy==1.26.4' 'scipy==1.15.3' 'pandas==2.2.3' \
    'rdkit==2024.9.6' 'e3nn==0.5.8' 'torch-geometric==2.6.1' \
    spyrmsd networkx PyYAML tqdm matplotlib

RUN $CONDA_DIR/bin/python -m pip install --no-cache-dir --no-index \
    --find-links https://data.pyg.org/whl/torch-2.7.1+cu128.html \
    'torch-scatter==2.1.2+pt27cu128' 'torch-cluster==1.6.3+pt27cu128' \
 && $CONDA_DIR/bin/python -m pip check \
 && $CONDA_DIR/bin/python -c 'import torch, torch_geometric, torch_scatter, torch_cluster; from e3nn import o3; from rdkit.Chem import AllChem; assert torch.version.cuda == "12.8"'

RUN mkdir -p /workspace /home/jovyan /var/run/sshd /root/.ssh /var/log/supervisor

# 构建前将占位符改为新的 SSH 密码。
RUN ssh_password='REPLACE_WITH_A_NEW_SSH_PASSWORD' && \
    test "$ssh_password" != REPLACE_WITH_A_NEW_SSH_PASSWORD && \
    printf 'root:%s\n' "$ssh_password" | chpasswd && \
    printf '%s\n' 'PermitRootLogin yes' 'PasswordAuthentication yes' \
        > /etc/ssh/sshd_config.d/00-bishe.conf

ENV NB_PREFIX=""

RUN cat > /etc/supervisor/supervisord.conf <<'EOF'
[supervisord]
nodaemon=true
logfile=/var/log/supervisor/supervisord.log
pidfile=/var/run/supervisord.pid
childlogdir=/var/log/supervisor

[unix_http_server]
file=/var/run/supervisor.sock
chmod=0700

[supervisorctl]
serverurl=unix:///var/run/supervisor.sock

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface

[program:sshd]
command=/usr/sbin/sshd -D -e
autostart=true
autorestart=true
priority=10
stdout_logfile=/var/log/supervisor/sshd.log
stderr_logfile=/var/log/supervisor/sshd.err.log

[program:jupyter]
command=/opt/conda/bin/jupyter lab --ServerApp.root_dir=/home/jovyan --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token='' --ServerApp.password='' --ServerApp.allow_origin='*' --ServerApp.base_url=%(ENV_NB_PREFIX)s
autostart=true
autorestart=true
priority=30
stdout_logfile=/var/log/supervisor/jupyter.out.log
stderr_logfile=/var/log/supervisor/jupyter.err.log
environment=PATH="/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",SHELL="/bin/bash",NB_PREFIX="%(ENV_NB_PREFIX)s"
EOF

RUN cat > /start.sh <<'EOF'
#!/bin/bash
set -e

mkdir -p /var/run/sshd /var/log/supervisor
export NB_PREFIX="${NB_PREFIX:-}"

exec /usr/bin/supervisord -n -c /etc/supervisor/supervisord.conf
EOF

RUN chmod +x /start.sh

EXPOSE 22 8888
WORKDIR /home/jovyan

CMD ["/start.sh"]
