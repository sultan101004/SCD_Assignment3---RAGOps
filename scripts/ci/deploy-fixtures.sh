#!/usr/bin/env bash
# Deploy the ci overlay with the given images, index the fixture corpus with the indexer
# Job, and wait until the api rollout is complete. Usage:
#   scripts/ci/deploy-fixtures.sh <api-image> <ui-image> <indexer-image>
set -euo pipefail
API_IMAGE=$1 UI_IMAGE=$2 INDEXER_IMAGE=$3
: "${OLLAMA_IP:?run scripts/ci/kind-up.sh first}"
NS=rahbar
WORK=$(mktemp -d)
cp -r k8s "$WORK/"
(
  cd "$WORK/k8s/overlays/ci"
  kustomize edit set image "rahbar-api=$API_IMAGE" "rahbar-ui=$UI_IMAGE" "rahbar-indexer=$INDEXER_IMAGE"
)
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
# Stage the complete input before starting the indexer. The PVC also holds its archive.
kubectl apply -f "$WORK/k8s/base/corpus-pvc.yaml"
kubectl apply -n "$NS" -f "$WORK/k8s/tools/corpus-loader.yaml"
kubectl wait -n "$NS" --for=condition=Ready pod/corpus-loader --timeout=120s
(cd eval/fixtures && tar -cf - -- ./*.md) | kubectl exec -i -n "$NS" corpus-loader -- tar xf - -C /corpus
kubectl delete pod corpus-loader -n "$NS" --wait=true
kustomize build "$WORK/k8s/overlays/ci" | sed "s/OLLAMA_HOST_IP/$OLLAMA_IP/g" | kubectl apply -f -

kubectl rollout status statefulset/chroma -n "$NS" --timeout=300s
if ! kubectl wait --for=condition=complete job/indexer -n "$NS" --timeout=600s; then
  kubectl describe job/indexer -n "$NS"; kubectl logs -n "$NS" job/indexer --all-containers || true
  exit 1
fi
kubectl logs -n "$NS" job/indexer | tail -5
if ! kubectl rollout status deployment/api -n "$NS" --timeout=300s; then
  kubectl get pods -n "$NS"; kubectl describe pods -n "$NS" -l app=api | tail -40
  kubectl logs -n "$NS" -l app=api --tail=50 || true
  exit 1
fi
kubectl rollout status deployment/ui -n "$NS" --timeout=180s
# readiness can flap once while the index swap settles: wait until every api pod is Ready
kubectl wait --for=condition=Ready pod -l app=api -n "$NS" --timeout=180s
kubectl get endpoints api -n "$NS"
kubectl get pods,svc,ingress,endpoints -n "$NS"
