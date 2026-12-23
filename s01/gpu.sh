#!/bin/sh
# Is there a GPU? Ask four places, not one.
if command -v nvidia-smi > /dev/null ; then echo "nvidia-smi:       present"
else echo "nvidia-smi:       not installed" ; fi
N=$(ls /dev/nvidia* 2> /dev/null | wc -l)
echo "/dev/nvidia*:     $N device files"
echo "docker runtimes:  $(docker info --format '{{range $k, $v := .Runtimes}}{{$k}} {{end}}')"
echo "pci display devices:"
lspci | grep -iE 'vga|3d|display' | sed 's/^/  /'
