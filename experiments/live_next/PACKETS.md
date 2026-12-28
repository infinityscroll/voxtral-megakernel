# Packet phase experiment (16 kHz mono)

This is a **different input schedule**. Compare `source(path, delay_ms=d, aligned=True)` only against this module's `aligned=False` arm. Do not substitute either arm for a frozen measurement. There is no change to model delay, window contents or required lookahead.

`Layout(d).bounds(1)[1] % 320` is 200 for d = 240, 320, 400 and 480 ms. Each subsequent steady endpoint advances by 1,280 samples, exactly four packets. So release 200 samples at 12.5 ms, then 320 every 20 ms. The control releases 320 at 20 ms, then every 20 ms. In both arms truncate the last packet to real EOF, never pad or duplicate it. The number of packets can differ by one. `ends(n, delay_ms=d, aligned=...)` gives exclusive offsets for this 320-sample design. Although `source` accepts other sizes for compatibility, these predictions apply only to 320.

| Required exclusive endpoint | Control nominal wait | Aligned nominal wait |
| --- | ---: | ---: |
| Prefill (40 mod 320) | 280 samples / 17.5 ms | 160 samples / 10 ms |
| Steady (200 mod 320) | 120 samples / 7.5 ms | 0 samples / 0 ms |

These are **packet rounding waits**, not observed wall-time savings. They assume an untruncated packet and exclude EOF drain. They do not accumulate with tick count. Scheduler jitter, queue transit, backend work and consumer backlog can hide the difference. This requires control over packetization at the producer; a receiver cannot retrospectively split a late 320-sample packet to get earlier data.

## Replay contract

Use a spawn-safe entry point. The child opens the file and announces `('start', origin_ns, frames)`; by default the origin is 100 ms ahead of its monotonic clock. For each exclusive end `e`, it waits until `origin_ns + e * 62_500` **before requesting** the PCM from SoundFile. Early wakes recheck the deadline. Late wakes do not reset the clock. This simulates release, not a microphone or a guarantee against library/OS read-ahead. Only finite mono float32 is sent, without clipping. `('pcm', offset, due_ns, sent_ns, data)` timestamps the send attempt, not arrival. SoundFile returns a NumPy array as in the existing wire format.

The queue holds at most 256 messages. PCM enqueue never waits for the consumer. `('end', frames, sent_samples, dropped_samples, sha256_hex)` hashes all decoded float32 bytes in order, even dropped ones. Terminal status may block on queue space. Reject runs with drops, noncontiguous offsets, early sends, mismatched checksums/counts, producer errors or receive timeout (30 s per message). Compare arrival and decision times against the original required sample clock, not just packet deadlines.

Run `python -B -m unittest -v tests.test_offset_source` from the repository root with SoundFile and NumPy. The tests generate temporary synthetic WAVs only. Pure scheduling and mocked timeout tests also run under `python3 -BS`.
