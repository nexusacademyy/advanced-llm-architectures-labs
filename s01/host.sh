#!/bin/sh
# The host every lab in this course runs on - asked, not assumed.
. /etc/os-release
echo "os:              $PRETTY_NAME"
echo "kernel:          $(uname -r)"
echo "system python:   $(/usr/bin/python3 --version 2>&1)"
docker version --format 'docker engine:   {{.Server.Version}}'
echo "ra- containers:  $(docker ps -aq --filter name=^ra- | wc -l)"
