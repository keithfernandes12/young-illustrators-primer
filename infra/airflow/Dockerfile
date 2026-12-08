# Airflow with the primer package installed. Built by docker-compose.yaml at the repo root.
FROM apache/airflow:3.3.2-python3.12

WORKDIR /opt/primer
COPY --chown=airflow:root infra/airflow/requirements.txt ./airflow-requirements.txt
COPY --chown=airflow:root pyproject.toml README.md ./
COPY --chown=airflow:root src ./src

# Every dependency at an exact version (infra/airflow/requirements.txt, resolved under Airflow's own
# constraints), so two builds of this image install the same packages. Pinning apache-airflow in
# the same command stops our dependencies from changing the Airflow version. Then the package
# itself, editable and with --no-deps so nothing outside the lock is installed:
# docker-compose.yaml mounts ./src over /opt/primer/src, so code changes apply without a rebuild.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r airflow-requirements.txt \
 && pip install --no-cache-dir --no-deps -e .
