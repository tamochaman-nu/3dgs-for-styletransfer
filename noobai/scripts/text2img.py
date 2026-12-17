import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

MODEL = "Laxhar/noobai-XL-1.1"
pipe = StableDiffusionXLPipeline.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16
).to("cuda")
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# 予測タイプとβスケジュールを最初に確認（eps版なら "epsilon" になるはず）
print(pipe.scheduler.config.prediction_type, pipe.scheduler.config.beta_schedule)

POS = "masterpiece, best quality, newest, absurdres, highres, safe, "
NEG = ("nsfw, worst quality, old, early, low quality, lowres, signature, username, logo, "
       "bad hands, mutated hands, mammal, anthro, furry, ambiguous form, feral, semi-anthro")

g = torch.Generator("cuda").manual_seed(0)
img = pipe(
    prompt=POS + "1girl, solo, portrait, looking at viewer",
    negative_prompt=NEG,
    guidance_scale=5.5, num_inference_steps=28,
    width=1024, height=1024, generator=g,
).images[0]
img.save("t2i_test.png")