# Algiers traffic collector

Collects live and typical travel times from the Mapbox Directions API for
30 monitoring points in Algiers (Bab Ezzouar, Dar El Beida, El Harrach),
every 15 minutes, into a PostgreSQL database.

Runs on GitHub Actions (`.github/workflows/collect.yml`). The Mapbox token
and the database URL are GitHub Secrets; nothing secret is stored here.
