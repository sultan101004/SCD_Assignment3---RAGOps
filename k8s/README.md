# Kubernetes notes
Fresh cluster: follow the README quick start (`make up`), then `kubectl apply -k k8s/overlays/dev`
also creates the trace volume, results volume, `rahbar-gate` ConfigMap, `eval` Job and
`api-candidate` Deployment (k8s/base/ragops.yaml). Build the eval image with
`docker build -t rahbar-eval:dev -f eval/Dockerfile . && minikube image load rahbar-eval:dev`.
The api Deployment mounts the `rahbar-traces` PVC at `/traces` (`TRACE_DIR` in the ConfigMap).
Change a gate threshold: `kubectl edit configmap rahbar-gate -n rahbar`, then delete and re-create the eval Job.
Rollout: `kubectl rollout status deploy/api -n rahbar`; undo: `kubectl rollout undo deploy/api -n rahbar`.
Metrics: `kubectl port-forward svc/api 8000:8000 -n rahbar` then `curl localhost:8000/metrics`.
Evidence from running these on minikube is in docs/evidence/ragops/. Gate demo: `kubectl apply -f k8s/tools/gate-job.yaml`.
