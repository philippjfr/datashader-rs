#!/bin/bash
# usage: scripts/browser-lock.sh [--exclusive] cmd...
# Runs cmd while holding one of DSW_LOCK_SLOTS machine-wide browser slots (default 1 on macOS,
# 3 elsewhere), so only a few browser or server runs happen at a time across all worktrees and
# agents. --exclusive takes every slot, for benchmarks and anything whose timings or GPU use must
# not be shared; while one waits, no new shared run starts. Blocks until it gets its slots (polls,
# max 30 min).
exclusive=0
if [ "$1" = "--exclusive" ]; then exclusive=1; shift; fi
if [ "$(uname -s)" = Darwin ]; then default_slots=1; else default_slots=3; fi
slots="${DSW_LOCK_SLOTS:-$default_slots}"
case "$slots" in ''|*[!0-9]*|0) echo "browser-lock: DSW_LOCK_SLOTS must be a positive integer" >&2; exit 2;; esac
dir="$(dirname "${DSW_LOCK:-$HOME/.cache/datashader-rs/browser.lock}")"
base="$(basename "${DSW_LOCK:-$HOME/.cache/datashader-rs/browser.lock}")"
mkdir -p "$dir"
exec perl -e '
  use Fcntl qw(:flock);
  my ($dir, $base, $slots, $exclusive) = splice(@ARGV, 0, 4);
  my @files = map { $_ == 0 ? "$dir/$base" : "$dir/$base.$_" } 0 .. $slots - 1;
  # An exclusive run holds the intent lock from the moment it starts waiting, and a shared run
  # only takes a slot while it can get the intent lock shared, so a stream of shared runs cannot
  # starve an exclusive one.
  open(my $intent, ">>", "$dir/$base.exclusive") or die "lock: $!";
  my (@held, $have_intent);
  for (my $i = 0; ; $i++) {
    if ($exclusive) {
      $have_intent ||= flock($intent, LOCK_EX|LOCK_NB);
      if ($have_intent) {
        for my $f (@files[scalar(@held) .. $#files]) {
          open(my $fh, ">>", $f) or die "lock: $!";
          last unless flock($fh, LOCK_EX|LOCK_NB);
          push @held, $fh;
        }
      }
    } elsif (flock($intent, LOCK_SH|LOCK_NB)) {
      for my $f (@files) {
        open(my $fh, ">>", $f) or die "lock: $!";
        if (flock($fh, LOCK_EX|LOCK_NB)) { push @held, $fh; last; }
      }
      flock($intent, LOCK_UN);
    }
    last if @held == ($exclusive ? $slots : 1);
    die "browser-lock: waited 30 min, giving up\n" if $i > 900;
    print STDERR "browser-lock: waiting for " . ($exclusive ? "all $slots slots" : "a free slot") . " in $dir\n" if $i == 0;
    sleep 2;
  }
  my $pid = fork; die "browser-lock: fork: $!\n" unless defined $pid;
  if (!$pid) { exec @ARGV; exit 127 }
  # Forward TERM and HUP so the command does not outlive the slot it was given.
  $SIG{$_} = sub { kill $_[0], $pid } for qw(TERM HUP);
  waitpid($pid, 0);
  exit($? & 127 ? 128 + ($? & 127) : $? >> 8)' "$dir" "$base" "$slots" "$exclusive" "$@"
