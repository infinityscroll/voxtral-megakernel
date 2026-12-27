"""Optional checkpoint-free exercise of the actual pinned BF16 processor + model API."""
import argparse
import platform
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, VoxtralRealtimeForConditionalGeneration
from vox.assets import MODEL_DIR, cases, digest, save, verify_configs
from vox.runtime import B, CACHED, encode, prefill, reference, time_vector, processor, pcm, input_features


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    opts=ap.parse_args()
    torch.manual_seed(2602)
    torch.set_num_threads(1)
    verify_configs(MODEL_DIR)
    proc=processor()
    cfg=AutoConfig.from_pretrained(str(MODEL_DIR),local_files_only=True)
    # A deliberately tiny *random* HF model, not a real-model inference result.
    for c in [cfg.text_config,cfg.audio_config]:
        c.hidden_size=64
        c.num_attention_heads=4
        c.head_dim=16
        c.num_hidden_layers=2
        c.intermediate_size=128
        c._attn_implementation='eager'
    cfg.audio_config.num_key_value_heads=4
    cfg.text_config.num_key_value_heads=2
    cfg.text_config.sliding_window=42
    cfg.hidden_size=64
    cfg.text_config.vocab_size=256
    cfg._attn_implementation='eager'
    model=VoxtralRealtimeForConditionalGeneration(cfg).to(B).eval()
    row,path=next(cases('debug'))
    batch=input_features(proc,pcm(path))
    features=encode(model,proc,path)
    t=time_vector(model)
    out=prefill(model,features,t)
    tokens=batch.input_ids.tolist()[0]
    lengths=[]
    worst=0.
    for p in range(CACHED,CACHED+10):
        token=int(out.logits.argmax())
        tokens.append(token)
        out=reference(model,torch.tensor([[token]]),features[:,p:p+1],t,out.cache)
        direct=reference(model,torch.tensor([tokens]),features[:,:p+1],t)
        err=(out.logits.float()-direct.logits.float()).abs().max().item()
        if not torch.isfinite(out.logits).all() or err>0.02: raise AssertionError((p,err))
        worst=max(worst,err)
        length=out.cache.layers[0].keys.shape[-2]
        assert out.cache.get_seq_length()==p+1 and length==min(p+1,41)
        lengths.append(length)
    assert features.dtype==B and out.logits.shape==(256,)
    assert model.lm_head.weight.data_ptr()==model.model.language_model.embed_tokens.weight.data_ptr()
    result=dict(status='PASS',scope='random two-layer CPU BF16 model; not a transcription or CUDA result',
                torch=torch.__version__,transformers=transformers.__version__,architecture=platform.machine(),
                file=row['id'],sha256=digest(path),prompt=CACHED,delay=int(batch.num_delay_tokens),
                mel_shape=list(batch.input_features.shape),projected_shape=list(features.shape),
                cache_lengths=lengths,max_logit_abs=worst)
    save(opts.out,result)
    print(result)


if __name__=='__main__': main()
