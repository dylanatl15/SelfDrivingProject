# Car hub: car.dylantamayo.dev. Build context is the REPOSITORY ROOT (it needs car/ for the
# Gradle build and car/web for the page):
#
#   docker build -f car/server/Dockerfile -t carhub .
#
# See car/server/README.md for the compose service and the secrets it needs.

FROM eclipse-temurin:17-jdk AS build
WORKDIR /src/car
COPY car/gradlew car/settings.gradle.kts car/build.gradle.kts car/gradle.properties ./
COPY car/gradle gradle
COPY car/core core
COPY car/hub hub
COPY car/server server
# :android is a settings include; the hub never builds it, so give Gradle an empty stand-in.
RUN sed -i 's/, ":android"//' settings.gradle.kts \
 && ./gradlew --no-daemon :server:installDist -x test

FROM eclipse-temurin:17-jre
RUN useradd --system --uid 10001 car && mkdir /data && chown car /data
COPY --from=build /src/car/server/build/install/server /app
COPY car/web /web
USER car
ENV WEB_DIR=/web USERS_FILE=/data/users.txt PORT=8081
EXPOSE 8081
VOLUME /data
ENTRYPOINT ["/app/bin/server"]
