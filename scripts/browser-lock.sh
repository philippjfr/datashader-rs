#!/bin/bash
# usage: scripts/browser-lock.sh cmd...
# Runs cmd while holding a machine-wide lock, so at most one browser or server run happens at a
# time across all worktrees and agents. Blocks until the lock is free (polls, max 30 min).
lock="${DSW_LOCK:-$HOME/.cache/datashader-web/browser.lock}"
mkdir -p "$(dirname "$lock")"
exec perl -e '
  use Fcntl qw(:flock); $f=shift; open(my $fh, ">>", $f) or die "lock: $!";
  for ($i=0; !flock($fh, LOCK_EX|LOCK_NB); $i++) {
    die "browser-lock: waited 30 min, giving up\n" if $i > 900;
    print STDERR "browser-lock: waiting for $f\n" if $i == 0; sleep 2;
  }
  $pid=fork; if(!$pid){ exec @ARGV; exit 127 } waitpid($pid,0); exit($?>>8)' "$lock" "$@"
