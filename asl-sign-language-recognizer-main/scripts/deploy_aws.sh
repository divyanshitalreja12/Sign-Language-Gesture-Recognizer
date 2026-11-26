#!/usr/bin/env bash
# Run on the SignScope EC2 instance through AWS Systems Manager.
set -euo pipefail

image=${1:?Pass the ECR image URI with its digest}
region=${2:?Pass the AWS region}
registry=${image%%/*}
app=asl-recognizer
root=/var/lib/signscope-deploy
umask 077
mkdir -p "$root"

exec 9>"$root/deploy.lock"
flock 9

install -d -m 0700 -o 10001 -g 10001 "$root/state"
if [[ ! -s "$root/app.env" ]]; then
    printf 'JWT_SECRET=%s\n' "$(openssl rand -hex 32)" > "$root/app.env.tmp"
    mv "$root/app.env.tmp" "$root/app.env"
fi

export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d)
rollback_name=""
switched=false

cleanup() {
    local result=$?
    if (( result != 0 )) && [[ "$switched" == true ]]; then
        docker logs --tail 80 "$app" >&2 || true
        docker rm -f "$app" >/dev/null 2>&1 || true
        if [[ -n "$rollback_name" ]]; then
            docker rename "$rollback_name" "$app"
            docker start "$app"
        fi
    fi
    rm -rf "$DOCKER_CONFIG"
}
trap cleanup EXIT

aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
docker pull "$image"
previous_image=""
if docker container inspect "$app" >/dev/null 2>&1; then
    previous_image=$(docker inspect --format '{{.Image}}' "$app")
    rollback_name="$app-previous-$(date +%s)"
    docker rename "$app" "$rollback_name"
    switched=true
    docker stop --time 20 "$rollback_name"
fi
switched=true

docker run -d --name "$app" --restart unless-stopped \
    --publish 127.0.0.1:80:8010 \
    --mount "type=bind,source=$root/state,target=/var/lib/signscope" \
    --env-file "$root/app.env" \
    --security-opt no-new-privileges \
    --log-opt max-size=10m --log-opt max-file=3 \
    "$image"

health_url=http://127.0.0.1/api/v1/health
for attempt in $(seq 1 30); do
    if curl -fsS --max-time 3 "$health_url" 2>/dev/null | python3 -c \
        'import json, sys; raise SystemExit(not json.load(sys.stdin).get("model_loaded"))' 2>/dev/null; then
        curl -fsS --max-time 5 http://127.0.0.1/ >/dev/null
        switched=false
        if [[ -n "$rollback_name" ]]; then
            docker rm "$rollback_name"
            docker image rm "$previous_image" >/dev/null 2>&1 || true
        fi
        printf 'SignScope is healthy on %s\n' "$image"
        exit 0
    fi
    sleep 2
done

echo "SignScope failed its readiness check" >&2
exit 1
