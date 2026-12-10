cbuffer Params : register(b0) { float4 tint; float threshold; };
Texture2D tex : register(t0);
SamplerState samp : register(s0);
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target {
    float4 c = tex.Sample(samp, i.uv) * tint;
    if (c.a < threshold) { discard; }
    float4 acc = 0;
    for (int k = 0; k < 4; ++k) { acc += c * (k + 1); }
    return acc / 10.0;
}
