"""Render RAHBAR manifests with the selected cluster's Ollama egress settings."""

from __future__ import annotations

import argparse
import ipaddress
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import yaml


def resolve_address(host: str, profile: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
            raise ValueError(f"Invalid Ollama hostname: {host}") from None
        reply = subprocess.check_output(
            ["minikube", "-p", profile, "ssh", "--", "getent", "ahostsv4", host], text=True,
        )
        if not reply.split():
            raise ValueError(f"{host} has no IPv4 address in Minikube profile {profile}")
        return reply.split()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--profile", default="minikube")
    parser.add_argument("--namespace")
    parser.add_argument("--image-tag")
    parser.add_argument("--image-prefix", help="registry/repository prefix for the RAHBAR images")
    parser.add_argument("--ingress-host")
    parser.add_argument("--ollama-url")
    parser.add_argument("--ollama-ip", help="override DNS discovery from the Minikube node")
    args = parser.parse_args()
    try:
        rendered = subprocess.check_output(["kubectl", "kustomize", str(args.overlay)], text=True)
        objects = list(yaml.safe_load_all(rendered))
        config = next(obj["data"] for obj in objects if obj["kind"] == "ConfigMap"
                      and obj["metadata"]["name"] == "rahbar-config")
        if args.ollama_url:
            config["OLLAMA_URL"] = args.ollama_url
        endpoint = urlsplit(config["OLLAMA_URL"])
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("OLLAMA_URL must be an HTTP(S) URL with a hostname")
        policies = [rule for obj in objects if obj["kind"] == "NetworkPolicy"
                    for rule in obj["spec"].get("egress", [])
                    if any(peer.get("ipBlock", {}).get("cidr") == "127.0.0.1/32"
                           for peer in rule.get("to", []))]
        if policies:
            address = ipaddress.ip_address(args.ollama_ip or resolve_address(
                endpoint.hostname, args.profile,
            ))
            port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
            for rule in policies:
                rule["to"] = [{"ipBlock": {"cidr": f"{address}/{address.max_prefixlen}"}}]
                rule["ports"] = [{"protocol": "TCP", "port": port}]
        for obj in objects:
            if args.namespace:
                if obj["kind"] == "Namespace":
                    obj["metadata"]["name"] = args.namespace
                elif "namespace" in obj["metadata"]:
                    obj["metadata"]["namespace"] = args.namespace
            if args.ingress_host and obj["kind"] == "Ingress":
                for rule in obj["spec"].get("rules", []):
                    rule["host"] = args.ingress_host
            if (args.image_tag or args.image_prefix) and obj["kind"] in {
                "Deployment", "Job", "CronJob",
            }:
                workload = obj["spec"]
                if obj["kind"] == "CronJob":
                    workload = workload["jobTemplate"]["spec"]
                for container in workload["template"]["spec"]["containers"]:
                    prefix, delimiter, reference = container["image"].rpartition("/")
                    name = reference.split("@", 1)[0].split(":", 1)[0]
                    if name in {"rahbar-api", "rahbar-ui", "rahbar-indexer"}:
                        repository = f"{prefix}{delimiter}{name}"
                        if args.image_prefix:
                            repository = f"{args.image_prefix.rstrip('-')}-{name.removeprefix('rahbar-')}"
                        container["image"] = (f"{repository}:{args.image_tag}" if args.image_tag
                                              else repository + reference[len(name):])
        print(yaml.safe_dump_all(objects, sort_keys=False), end="")
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(f"{exc}. Set --ollama-ip if node DNS discovery is unavailable.")


if __name__ == "__main__":
    main()
