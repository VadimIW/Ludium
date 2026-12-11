# The existing Ludium image supplies torch 2.4, diffusers 0.30.3 and the same
# foreground extraction as the CRM baseline. Its worker is never started here.
FROM docker-crm_views:latest
WORKDIR /opt/mv
ENV PYTHONPATH=/opt/mv:/app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 U2NET_HOME=/models/rembg
HEALTHCHECK NONE
COPY --from=mv_src LICENSE /opt/mv/LICENSE-MV-Adapter
COPY --from=mv_src mvadapter/pipelines/pipeline_mvadapter_i2mv_sdxl.py mvadapter/pipelines/
COPY --from=mv_src mvadapter/loaders/custom_adapter.py mvadapter/loaders/__init__.py mvadapter/loaders/
COPY --from=mv_src mvadapter/models/attention_processor.py mvadapter/models/
COPY --from=mv_src mvadapter/schedulers/scheduler_utils.py mvadapter/schedulers/scheduling_shift_snr.py mvadapter/schedulers/
COPY --from=mv_src mvadapter/utils/geometry.py mvadapter/utils/
COPY weights.lock.json download.py prepare.py install_weights.py inference_cache.py conditioning.py run.py test_worker.py ./
RUN python inference_cache.py && python -m unittest -v test_worker
ENTRYPOINT ["python", "/opt/mv/run.py"]
CMD ["--help"]
