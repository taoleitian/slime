#!/usr/bin/env bash

repository_prerequisites() {
    dpkg -s apt-transport-https &>/dev/null || {
        echo "[INFO] Installing prerequisites for adding new repositories..."
        sudo apt-get update
        sudo apt-get install -y apt-transport-https ca-certificates curl
    }
}

k8s_key() {
    # Add Kubernetes APT repository GPG key if not already present - not sure if they will rotate the keys for different versions
    # but it's not harmful to have multiple keys
    stat /etc/apt/keyrings/kubernetes-v1.32-apt-keyring.gpg &>/dev/null || {
        curl -fsSL https://pkgs.k8s.io/core:/stable:/v1.32/deb/Release.key | sudo gpg --dearmor -o /etc/apt/keyrings/kubernetes-v1.32-apt-keyring.gpg
    }
}

check_existing_k8s_repo() {
    echo "[INFO] Checking for existing Kubernetes APT repository configurations..."
    SOURCES_FILES=$(grep -l "https://pkgs.k8s.io" /etc/apt/sources.list.d/*)
    for file in $SOURCES_FILES; do
        echo "[INFO] Found existing Kubernetes APT repository configuration: $file"
        sha256sum "$file" | cut -d' ' -f1 | grep "c57a8cd4e6887639893af2c21660fed4b578ba80c93a74737083a5c4d7490403" &>/dev/null || {
            prompt_remove_old_repo "$file" 
            return $?
        }
    done
    return 1
}

prompt_remove_old_repo() {
    REPOFILE=$1
    echo "[INFO] Prompting user to remove old Kubernetes APT repository configuration..."
    while true; do
        echo "[WARNING] An existing Kubernetes APT repository configuration was found that may conflict with the new setup."
        echo "File: $REPOFILE"
        read -p "Do you want to remove the old repository configuration? (y/n): " choice
        case "$choice" in
            y|Y ) sudo rm $REPOFILE
                  echo "[INFO] Old repository configuration removed." && return 1;;
            n|N ) echo "Please ensure that the existing repository does not conflict with the new setup." && return 0;;
            * ) echo "Invalid choice. Please run the script again and choose y or n."
        esac
    done
}

k8s_repository() {
    check_existing_k8s_repo && return
    stat /etc/apt/sources.list.d/kubernetes.list &>/dev/null || {
        echo 'deb [signed-by=/etc/apt/keyrings/kubernetes-v1.32-apt-keyring.gpg] https://pkgs.k8s.io/core:/stable:/v1.32/deb/ /' | sudo tee /etc/apt/sources.list.d/kubernetes.list >/dev/null
    }
}

k8s_binaries() {
    which kubectl &>/dev/null && return
    sudo apt-get update
    sudo apt-get install -y kubectl
}

k8s_krew() {
    if [ -x ~/.krew/bin/kubectl-krew ]; then
        return
    fi
    cd "$(mktemp -d)" &&
    OS="$(uname | tr '[:upper:]' '[:lower:]')" &&
    ARCH="$(uname -m | sed -e 's/x86_64/amd64/' -e 's/\(arm\)\(64\)\?.*/\1\2/' -e 's/aarch64$/arm64/')" &&
    KREW="krew-${OS}_${ARCH}" &&
    curl -fsSLO "https://github.com/kubernetes-sigs/krew/releases/latest/download/${KREW}.tar.gz" &&
    tar zxvf "${KREW}.tar.gz" &&
    ./"${KREW}" install krew
    KREW_PATH_LINE='export PATH="${KREW_ROOT:-$HOME/.krew}/bin:$PATH"'
    if ! grep -qxF "$KREW_PATH_LINE" ~/.bashrc; then
        echo "$KREW_PATH_LINE" >> ~/.bashrc
    fi
    if [ ! -f /etc/profile.d/krew.sh ]; then
        echo "$KREW_PATH_LINE" | sudo tee /etc/profile.d/krew.sh >/dev/null
    fi
    echo "[INFO] Krew installed successfully."
    export PATH="${KREW_ROOT:-$HOME/.krew}/bin:$PATH"
    kubectl krew install oidc-login
}

wsl2() {
    uname -r | grep -q "WSL2" && return 0 || return 1
}

kubeconfig_backup() {
    if [ -f $HOME/.kube/config ]; then
        timestamp=$(date +%y%m%d%H%M)
        cp $HOME/.kube/config $HOME/.kube/config-${timestamp}.bak
        echo "[INFO] Existing kubeconfig backed up to $HOME/.kube/config-${timestamp}.bak"
    fi
}

write_kubeconfig() {
    mkdir -p $HOME/.kube
    cat <<'EOF' > "$HOME/.kube/config"
apiVersion: v1
clusters:
- cluster:
    server: https://msr02.gw.lambda.ai
  name: msr02
contexts:
- context:
    cluster: msr02
    namespace: bonete54
    user: oidc
  name: oidc@msr02
current-context: oidc@msr02
kind: Config
preferences: {}
users:
- name: oidc
  user:
    exec:
      apiVersion: client.authentication.k8s.io/v1
      args:
        - oidc-login
        - get-token
        - --skip-open-browser
        - --grant-type=device-code
        - --oidc-issuer-url=https://auth.lambdalabs.com/
        - --oidc-client-id=FkDN3B4toTrDElMTpzBbTpIdqGLiZHKp
        - --oidc-extra-scope=openid,profile,email,offline_access
      command: kubectl
      env: null
      interactiveMode: Never
      provideClusterInfo: false
EOF

    echo "[INFO] New kubeconfig written to $HOME/.kube/config"
}

namespace_setup() {
    # Set namespace based on user's external:msr* group
        USER_GROUP=$(kubectl auth whoami | awk '/Groups/{getline; print}' | tr -d '[],' | tr ' ' '\n' | grep -Ei '^(external:)?bonete[0-9]+(-scalt-)?esg$' | sed -E 's/^external://; s/(-scalt-)?esg$//' | head -n1)

    if [ -n "$USER_GROUP" ]; then
        kubectl config set-context --current --namespace=$USER_GROUP
        echo "[INFO] Namespace set to $USER_GROUP in kubeconfig."
    fi
}

edge_browser_helper() {
    if [ -x /usr/local/bin/open-browser-edge ]; then
        return
    fi
    sudo tee "/usr/local/bin/open-browser-edge" >/dev/null <<'EOF'
#!/usr/bin/env bash
set -e
url="$1"
# Use Windows start; suppress extra output
cmd.exe /c start "$url" >/dev/null 2>&1
EOF
    sudo chmod +x /usr/local/bin/open-browser-edge
}

kubeconfig_setup() {
    kubeconfig_backup
    write_kubeconfig
    purge_potential_existing_token
    if wsl2; then
        wsl2_config
    fi
    namespace_setup
}

wsl2_config() {
    # On WSL2, set up Edge browser helper and modify kubeconfig to use integrated auth instead of device code
    edge_browser_helper
    sed -i '/- --skip-open-browser$/s/--skip-open-browser/--browser-command=\/usr\/local\/bin\/open-browser-edge/' "$HOME/.kube/config"
    sed -i '/- --grant-type=device-code/d' "$HOME/.kube/config"
}

purge_potential_existing_token() {
    # clean up any existing tokens to avoid confusion, but we don't need extra noise
    kubectl oidc-login clean &>/dev/null
}

goodbye_messages() {
    echo "[INFO] Setup complete! ✅"
    echo "[INFO] You may need to restart your terminal or run 'source ~/.bashrc' to apply changes."
    echo "[INFO] To verify, run 'kubectl auth whoami' and check for your username and groups."
    echo "[INFO] If you encounter issues, please refer to the documentation or contact support."
}

repository_prerequisites
k8s_key
k8s_repository
k8s_binaries
k8s_krew
kubeconfig_setup
goodbye_messages