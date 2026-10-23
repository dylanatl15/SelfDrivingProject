# Car hub

Kotlin/Ktor relay between the phone (the car) and browsers: `car.dylantamayo.dev`.
Plan section 9; message formats are in `docs/carlink.md`.

```bash
docker build -f car/server/Dockerfile -t carhub .          # context = repo root
docker run --rm -it -v carhub_data:/data --entrypoint /app/bin/server carhub adduser <name>
```

Environment: `SESSION_KEY` (>= 32 chars), `CAR_TOKEN` (>= 24 chars, also entered in the phone's
settings), optional `SECURE_COOKIE` (default `true`; set `false` only for plain-HTTP local runs), `PUBLIC_VIDEO` (default `true`: logged-out viewers see video, only logged-in users get controls; a driver can switch it off from the page)
`PORT` (8081), `USERS_FILE` (`/data/users.txt`), `WEB_DIR` (`/web`). Secrets live in the compose
`.env`, never in this repo.

Compose service for `/home/dylan/my-server/dylantamayo/docker-compose.yml` (not added yet:
it needs the secrets and the `car.dylantamayo.dev` route in Cloudflare first):

```yaml
  carhub:
    build:
      context: ../SelfDrivingProject
      dockerfile: car/server/Dockerfile
    container_name: carhub
    restart: always
    mem_limit: 384m
    environment:
      - SESSION_KEY=${CARHUB_SESSION_KEY}
      - CAR_TOKEN=${CARHUB_CAR_TOKEN}
    volumes:
      - carhub_data:/data
    networks:
      - tunnel
```

Cloudflare Tunnel public hostname `car.dylantamayo.dev` -> `http://carhub:8081`. WebSockets
need no extra setting there.

Local test without the car: `node car/tools/fakecar.mjs ws://localhost:8081 <CAR_TOKEN> frame.jpg`.
