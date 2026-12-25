from flask import Flask, request, send_file
import io
import torch
from diffusers import IFPipeline, IFSuperResolutionPipeline
from diffusers.pipelines.deepfloyd_if import IFSafetyChecker, smart50_timesteps, smart100_timesteps
from flask_autoindex import AutoIndex

app = Flask(__name__)
AutoIndex(app, browse_root='output/')

NEGATIVE_PROMPT = "stupid, lame"
STYLE_PROMPT = "very profound, deep, inspiring"
STYLE_WEIGHT_I = 0.25
STYLE_WEIGHT_II = 0.5

device="cuda:0"
if_I = None
if_II = None


class SafetyChecker(IFSafetyChecker):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()  # transformers 5 cannot load a model without this call, and diffusers 0.43 leaves it out


def load_pipeline(pipeline_class, repo, **components):
    options = dict(variant="fp16", dtype=torch.float16)
    safety_checker = SafetyChecker.from_pretrained(repo, subfolder="safety_checker", **options)
    return pipeline_class.from_pretrained(repo, safety_checker=safety_checker, watermarker=None, **components, **options)


def load_models():
    global if_I, if_II
    stage_I = load_pipeline(IFPipeline, "DeepFloyd/IF-I-XL-v1.0")
    # The text encoder and the stage I model take turns on the GPU, together they need more than 24 GB.
    stage_I.enable_model_cpu_offload(device=device)
    if_II = load_pipeline(IFSuperResolutionPipeline, "DeepFloyd/IF-II-L-v1.0", text_encoder=None, tokenizer=None).to(device)
    if_I = stage_I


def generate(pipeline, style_embeds, style_weight, **kwargs):
    """Run a pipeline and blend in the noise predicted for the style prompt.

    The pipelines predict noise for [negative, prompt]. The hooks add the style prompt as a
    third entry and mix its prediction into the one for the prompt. As in deepfloyd_if, the
    style prompt also replaces the prompt in the text part of the timestep embedding.
    """
    def add_style(unet, args, kwargs):
        sample, timestep = args
        count = len(sample) // 2
        embeds = kwargs["encoder_hidden_states"]
        kwargs["encoder_hidden_states"] = torch.cat([embeds, style_embeds.to(embeds).expand(count, -1, -1)])
        if kwargs.get("class_labels") is not None:
            kwargs["class_labels"] = torch.cat([kwargs["class_labels"], kwargs["class_labels"][count:]])
        return (torch.cat([sample, sample[count:]]), timestep), kwargs

    def pool_style(add_embedding, args):
        negative, prompt, style = args[0].chunk(3)
        return (torch.cat([negative, style, style]),)

    def mix_style(unet, args, output):
        negative, prompt, style = output[0].chunk(3)
        noise, variance = prompt.chunk(2, dim=1)
        noise = torch.lerp(noise, style.chunk(2, dim=1)[0], style_weight)
        return (torch.cat([negative, torch.cat([noise, variance], dim=1)]),)

    hooks = [
        pipeline.unet.register_forward_pre_hook(add_style, with_kwargs=True),
        pipeline.unet.add_embedding.register_forward_pre_hook(pool_style),
        pipeline.unet.register_forward_hook(mix_style),
    ]
    try:
        return pipeline(**kwargs).images
    finally:
        for hook in hooks:
            hook.remove()


@app.route('/generate_image', methods=['POST'])
@torch.no_grad()
def generate_image():
    stage = int(request.form.get('stage'))
    prompt = request.form.get('prompt')
    if if_I is None:
        load_models()

    prompt_embeds, empty_embeds = if_I.encode_prompt(prompt, clean_caption=True)
    negative_embeds, _ = if_I.encode_prompt(NEGATIVE_PROMPT, do_classifier_free_guidance=False, clean_caption=True)
    style_embeds, _ = if_I.encode_prompt(STYLE_PROMPT, do_classifier_free_guidance=False, clean_caption=True)

    # The pipelines run the safety checker on "pil" output, so on the image that is sent back.
    images = generate(
        if_I, style_embeds, STYLE_WEIGHT_I,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_embeds,
        guidance_scale=7.0,
        timesteps=smart100_timesteps,
        output_type="pil" if stage == 1 else "pt",
    )
    if stage != 1:
        images = generate(
            if_II, style_embeds, STYLE_WEIGHT_II,
            image=images,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=empty_embeds,
            guidance_scale=4.0,
            timesteps=smart50_timesteps,
            output_type="pil",
        )

    byte_arr = io.BytesIO()
    images[0].save(byte_arr, format='PNG')
    byte_arr.seek(0)

    return send_file(byte_arr, mimetype='image/png')


if __name__ == '__main__':
    port=5000
    app.run(host='0.0.0.0', port=port)
