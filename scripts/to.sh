#!/bin/bash
# usage: scripts/to.sh SECONDS cmd...  (hard timeout, kills process group)
secs=$1; shift
perl -e 'use POSIX; $s=shift; $pid=fork; if(!$pid){setpgrp(0,0); exec @ARGV; exit 127} $SIG{ALRM}=sub{kill "TERM",-$pid; sleep 2; kill "KILL",-$pid; print STDERR "TIMEOUT after ${s}s\n"; exit 124}; alarm $s; waitpid($pid,0); exit($?&127 ? 128+($?&127) : $?>>8)' "$secs" "$@" < /dev/null
