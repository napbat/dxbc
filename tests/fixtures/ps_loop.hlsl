cbuffer Params : register(b0) { float4 tint; float threshold; int count; };
Texture2D tex : register(t0);
SamplerState samp : register(s0);
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target {
    float4 c = tex.Sample(samp, i.uv) * tint;
    float4 acc = 0;
    [loop] for (int k = 0; k < count; ++k) { acc += c * (k + 1); if (acc.x > threshold) break; }
    if (c.a < threshold) { acc = acc * 2; } else { acc = acc + tint; }
    return acc / 10.0;
}
