#!/bin/bash
# usage: scripts/browser-lock.sh [--exclusive] cmd...
# Runs cmd while holding one of DSW_LOCK_SLOTS machine-wide browser slots (default 1 on macOS,
# 3 elsewhere), so only a few browser or server runs happen at a time across all worktrees and
# agents. --exclusive takes every slot, for benchmarks and anything whose timings or GPU use must
# not be shared. Blocks until it gets its slots (polls, max 30 min).
exclusive=0
if [ "$1" = "--exclusive" ]; then exclusive=1; shift; fi
if [ "$(uname -s)" = Darwin ]; then default_slots=1; else default_slots=3; fi
slots="${DSW_LOCK_SLOTS:-$default_slots}"
dir="$(dirname "${DSW_LOCK:-$HOME/.cache/datashader-rs/browser.lock}")"
base="$(basename "${DSW_LOCK:-$HOME/.cache/datashader-rs/browser.lock}")"
mkdir -p "$dir"
exec perl -e '
  use Fcntl qw(:flock);
  my ($dir, $base, $slots, $exclusive) = splice(@ARGV, 0, 4);
  my @files = map { $_ == 0 ? "$dir/$base" : "$dir/$base.$_" } 0 .. $slots - 1;
  my @held;
  for (my $i = 0; ; $i++) {
    # Exclusive runs take the slots in order, so two of them cannot deadlock; shared runs take
    # any free slot.
    my @want = $exclusive ? grep { my $f = $_; !grep { $_->[0] eq $f } @held } @files : @files;
    for my $f (@want) {
      open(my $fh, ">>", $f) or die "lock: $!";
      if (flock($fh, LOCK_EX|LOCK_NB)) { push @held, [$f, $fh]; last unless $exclusive; }
      elsif ($exclusive) { last; }
    }
    last if @held == ($exclusive ? $slots : 1);
    die "browser-lock: waited 30 min, giving up\n" if $i > 900;
    print STDERR "browser-lock: waiting for " . ($exclusive ? "all $slots slots" : "a free slot") . " in $dir\n" if $i == 0;
    sleep 2;
  }
  $pid = fork; if (!$pid) { exec @ARGV; exit 127 } waitpid($pid, 0); exit($? >> 8)' "$dir" "$base" "$slots" "$exclusive" "$@"
