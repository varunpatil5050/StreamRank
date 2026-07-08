#!/bin/bash
# Runs on FIRST postgres volume init only (docker-entrypoint-initdb.d).
# MLflow gets its own database: its backend store owns an `experiments` table that
# collides with streamrank's rule-1 experiments table if they share a schema.
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
    CREATE DATABASE mlflow OWNER $POSTGRES_USER;
EOSQL
