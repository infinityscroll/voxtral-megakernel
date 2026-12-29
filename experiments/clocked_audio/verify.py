"""Join the installed wheel, strict encoder replay and packet-clocks records. No GPU."""
import json
from pathlib import Path

if __package__:
    from . import clocked as c
else:
    import clocked as c

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'clocked_audio'
DECODER = 'c9336b32acd87ef2bd9b3f1ef6ea4a8b8aaeab304f8bf49c64d969c7308e1f08'
AUDIO = 'ee0eeb7c9f987695b0dad7ffa57bbd6cf3f769cb84f14143cead149393e75d93'
WHEEL = 'db1a1c6b4e45ca6e1dea983a3a68bdfd8a4d1e96b5d274749d5f31e059629b81'
DRIVER = '7ce585a9771a6490325bc1ce3e23fb021ab180402dceab2294e076ff4c642987'
GATE = 'HF SDPA finite BF16 bits: conv tails, hidden, adapter, every retained key and value at all 32 layers'


def load(path):
    return json.loads(path.read_bytes())


def inventory(root):
    index = root / 'INDEX.sha256'
    paths = sorted(root.rglob('*'))
    c.require(not any(p.is_symlink() for p in paths), 'link in archive')
    actual = ''.join(f'{c.file_hash(p)}  {p.relative_to(root).as_posix()}\n' for p in paths
                     if p.is_file() and p != index)
    c.require(c.file_hash(index) == '7ed209db1790ce90c26c7270e19f3e57a89b9523f04164292ec5c2b99c63dd02'
              and actual.encode() == index.read_bytes(), 'different packet experiment')
    ev = load(root / 'evidence.json')
    c.require(ev['source'] == '21b4beffbcf16ced943f70dba000305973bba632'
              and ev['sender_sha256'] == c.file_hash(Path(c.__file__)) and not ev['release_qualified']
              and ev['wheels_sha256'] == {
                  'audio_sass-1.0.0.dev6-py3-none-any.whl':
                      '304ab530dd51e0a9b6cb8462d91ce5fe209b9b66e3b28f6e013c7e46e2cf8154',
                  'audio_sass_ordered4-0.1.0.dev1-py3-none-any.whl': WHEEL,
              } and all(stage['exit_status'] == 0 for stage in ev['stages'].values()), 'different run')


def verify(root=ROOT):
    inventory(root)
    installed_check(root)
    return c.check(root / 'clocked')


def installed_check(root):
    plan = load(root / 'clocked/plan.json')
    c.require(plan == c.plan(c.file_hash(root / 'demo.json'), DECODER, AUDIO), 'wrong source, demo or binaries')
    demo = load(root / 'demo.json')
    c.require(
        demo['proof_sha256'] == c.file_hash(root / 'proof.json')
        and demo['sha256'] == WHEEL and demo['driver_sha256'] == DRIVER
        and demo['image_sha256'] == c.IMAGE and demo['installed'] == [v[0] for v in c.PACKAGES.values()]
        and demo['frontend'] == 'cached' and demo['kind'] == c.KIND
        and demo['status'] == 'PASS' and demo['decisions'] == 49
        and all(demo[k] is True for k in ('same_on_reuse', 'same_on_reopen', 'concurrent_rejected')),
        'wrong or incomplete installed proof',
    )
    proof = load(root / 'proof.json')
    h = load(root / 'host.json')
    ident = proof['identity']
    c.require(
        proof['status'] == 'PASS' and proof['phase'] == 'complete' and not proof['quick']
        and proof['audio'] == c.KIND and proof['gate'] == GATE and proof['release_qualified'] is False
        and proof['checkpoint_sha256'] == c.CHECKPOINT and proof['driver_sha256'] == DRIVER
        and proof['vox'] == dict(device=plan['device'], revision=c.VOX, binary_sha256=DECODER, model_revision=c.MODEL)
        and ident['role'] == 'development' and ident['capability'] == [12, 0]
        and all(h[k] == ident[k] for k in ('device', 'torch', 'driver', 'python', 'cuda'))
        and ident['device'] == plan['device'] and ident['torch'] == plan['torch'],
        'different device, checkpoint, precision or client',
    )
    speech = proof['speech']
    for row, count in ((proof, 480), (speech, 48)):
        a = row['encoder']
        c.require(
            row['stable_disjoint_buffers'] and row['stable_graph_executable']
            and row['checked_continuations'] == a['replays'] == count
            and a['encoder_positions'] == row['through_row'] == 156 + 4*count
            and a['fill_replays'] == min(149, count) and a['captures'] == a['setup_replays'] == 1
            and not a['failed'] and not a['eager_fill_ticks'] and a['setup_device_cursor_check']
            and a['audio_binary_sha256'] == AUDIO and a['native']['image_sha256'] == c.IMAGE
            and a['kind'] == c.KIND and a['native']['selected'] == a['variant'] == 'v1',
            'capture, cursor, image or reference-check mismatch',
        )
    c.require(speech['same_as_eager'] and speech['graph_reused'] and speech['decoder'] == 'full', 'speech parity')
    for side in ('eager', 'candidate'):
        v = speech[side]
        c.require(v['decisions'] == 49 and v['drain_decisions'] == 17 and v['pre_eof_commits'] == 6
                  and v['pre_eof_decisions'] == [11, 16, 18, 21, 27, 30]
                  and len(v['pre_eof_receipt_ms']) == 6 and max(v['pre_eof_receipt_ms']) < 3100
                  and v['ids_sha256'] == demo['ids_sha256'] and v['final_text_sha256'] == demo['text_sha256'],
                  'different decisions, visible speech or text')


if __name__ == '__main__':
    result = verify()
    print('Installed v1 + reference replay + six pairs. Device records, not fresh GPU inference.')
    for arm in c.ARMS:
        view = result['pooled'][arm]
        print(arm, 'scheduled → host ID (ms):', view['metrics']['scheduled_to_id'],
              'all visit p99 < 15:', view['all_visits_p99_lt_15ms'])
    print('P99 change (normal − aligned, ms):', result['effects']['scheduled_to_id']['p99'])
