# Shader fixtures

Each `.dxbc` file here was compiled from the `.hlsl` file that the table
names, with the compilers of the Windows Software Development Kit
10.0.26100 (`C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\`).
The compilers wrote the digest in each header, so the files are also the
oracle of the checksum.

## Shader Model 4 and 5

Compiler: `fxc.exe` 10.0.26100 (Microsoft (R) HLSL Shader Compiler 10.1).

| File | Command | Chunks |
| --- | --- | --- |
| `ps.dxbc` | `fxc /T ps_5_0 /E main /Fo ps.dxbc ps.hlsl` | `RDEF ISGN OSGN SHEX STAT` |
| `ps_sm4.dxbc` | `fxc /T ps_4_0 /E main /Fo ps_sm4.dxbc ps.hlsl` | `RDEF ISGN OSGN SHDR STAT` |
| `ps_sm41.dxbc` | `fxc /T ps_4_1 /E main /Fo ps_sm41.dxbc ps.hlsl` | `RDEF ISGN OSGN SHDR STAT` |
| `ps_sm51.dxbc` | `fxc /T ps_5_1 /E main /Fo ps_sm51.dxbc ps.hlsl` | `RDEF ISGN OSGN SHEX STAT` |
| `ps_loop.dxbc` | `fxc /T ps_5_0 /E main /Fo ps_loop.dxbc ps_loop.hlsl` | `RDEF ISGN OSGN SHEX STAT` |
| `vs.dxbc` | `fxc /T vs_5_0 /E main /Fo vs.dxbc vs.hlsl` | `RDEF ISGN OSGN SHEX STAT` |
| `cs.dxbc` | `fxc /T cs_5_0 /E main /Fo cs.dxbc cs.hlsl` | `RDEF ISGN OSGN SHEX STAT` |
| `hs.dxbc` | `fxc /T hs_5_0 /E hull_main /Fo hs.dxbc tess.hlsl` | `RDEF ISGN OSGN PCSG SHEX STAT` |
| `ds.dxbc` | `fxc /T ds_5_0 /E domain_main /Fo ds.dxbc tess.hlsl` | `RDEF ISGN PCSG OSGN SHEX STAT` |
| `gs.dxbc` | `fxc /T gs_5_0 /E geometry_main /Fo gs.dxbc tess.hlsl` | `RDEF ISGN OSG5 SHEX STAT` |

`ps.hlsl` is the source of five of these files. The compiler unrolls its loop
for each model below 5.1 and keeps the loop for 5.1, so the bodies differ.

## Shader Model 6

Compiler: `dxc.exe` 1.8.2502.11.

| File | Command | Chunks |
| --- | --- | --- |
| `ps_sm6.dxbc` | `dxc -T ps_6_0 -E main -Fo ps_sm6.dxbc ps.hlsl` | `SFI0 ISG1 OSG1 PSV0 STAT HASH DXIL` |
| `ps_sm6_debug.dxbc` | `dxc -T ps_6_0 -E main -Zi -Qembed_debug -Fo ps_sm6_debug.dxbc ps.hlsl` | `SFI0 ISG1 OSG1 PSV0 ILDB STAT ILDN HASH DXIL` |
| `ps_sm6_rootsig.dxbc` | `dxc -T ps_6_0 -E main -Fo ps_sm6_rootsig.dxbc rootsig.hlsl` | `SFI0 ISG1 OSG1 PSV0 RTS0 STAT HASH DXIL` |
| `lib.dxbc` | `dxc -T lib_6_3 -Fo lib.dxbc lib.hlsl` | `SFI0 VERS RDAT STAT HASH DXIL` |
