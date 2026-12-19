# resources

these are the atlases, tracts, brain meshes and the surface label that yabplot loads by name. each
one is downloaded the first time you use it ([where downloads go](#where-downloads-go)). to use your
own, see the tutorials on custom [cortical](tutorials/custom_cortical_atlas.ipynb) and
[subcortical](tutorials/custom_subcortical_atlas.ipynb) atlases,
[tracts](tutorials/plotting_tractometry.ipynb) and
[background meshes](tutorials/custom_background_mesh.ipynb).

where an atlas comes in several versions, click a small picture to see that version with its
numbers.

## cortex

pass the name to `atlas=` in `plot_cortical`, or in `plot_connectome` for the node positions.

### Desikan-Killiany

FreeSurfer's default parcellation, by gyri. 70 regions. [Desikan et al., 2006](https://doi.org/10.1016/j.neuroimage.2006.01.021), [Larivière et al., 2021](https://doi.org/10.1038/s41592-021-01186-4)

<figure class="yab-one" markdown="span">
![Desikan-Killiany, numbered](assets/resources/cortical-aparc.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='aparc', views=['left_lateral', 'left_medial'], style='toon',
                  labels=True, label_style='numbers')
```

??? note "the 70 region names of `aparc`"

    `L_bankssts`, `L_caudalanteriorcingulate`, `L_caudalmiddlefrontal`, `L_corpuscallosum`, `L_cuneus`, `L_entorhinal`, `L_fusiform`, `L_inferiorparietal`, `L_inferiortemporal`, `L_isthmuscingulate`, `L_lateraloccipital`, `L_lateralorbitofrontal`, `L_lingual`, `L_medialorbitofrontal`, `L_middletemporal`, `L_parahippocampal`, `L_paracentral`, `L_parsopercularis`, `L_parsorbitalis`, `L_parstriangularis`, `L_pericalcarine`, `L_postcentral`, `L_posteriorcingulate`, `L_precentral`, `L_precuneus`, `L_rostralanteriorcingulate`, `L_rostralmiddlefrontal`, `L_superiorfrontal`, `L_superiorparietal`, `L_superiortemporal`, `L_supramarginal`, `L_frontalpole`, `L_temporalpole`, `L_transversetemporal`, `L_insula`, `R_bankssts`, `R_caudalanteriorcingulate`, `R_caudalmiddlefrontal`, `R_corpuscallosum`, `R_cuneus`, `R_entorhinal`, `R_fusiform`, `R_inferiorparietal`, `R_inferiortemporal`, `R_isthmuscingulate`, `R_lateraloccipital`, `R_lateralorbitofrontal`, `R_lingual`, `R_medialorbitofrontal`, `R_middletemporal`, `R_parahippocampal`, `R_paracentral`, `R_parsopercularis`, `R_parsorbitalis`, `R_parstriangularis`, `R_pericalcarine`, `R_postcentral`, `R_posteriorcingulate`, `R_precentral`, `R_precuneus`, `R_rostralanteriorcingulate`, `R_rostralmiddlefrontal`, `R_superiorfrontal`, `R_superiorparietal`, `R_superiortemporal`, `R_supramarginal`, `R_frontalpole`, `R_temporalpole`, `R_transversetemporal`, `R_insula`

### Desikan-Killiany-Tourville

FreeSurfer's aparc.DKTatlas: the aparc regions with redrawn borders, without bankssts, corpuscallosum, frontalpole and temporalpole. 62 regions. [Klein & Tourville, 2012](https://doi.org/10.3389/fnins.2012.00171)

<figure class="yab-one" markdown="span">
![Desikan-Killiany-Tourville, numbered](assets/resources/cortical-dkt.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='dkt', views=['left_lateral', 'left_medial'], style='toon',
                  labels=True, label_style='numbers')
```

??? note "the 62 region names of `dkt`"

    `L_caudalanteriorcingulate`, `L_caudalmiddlefrontal`, `L_cuneus`, `L_entorhinal`, `L_fusiform`, `L_inferiorparietal`, `L_inferiortemporal`, `L_isthmuscingulate`, `L_lateraloccipital`, `L_lateralorbitofrontal`, `L_lingual`, `L_medialorbitofrontal`, `L_middletemporal`, `L_parahippocampal`, `L_paracentral`, `L_parsopercularis`, `L_parsorbitalis`, `L_parstriangularis`, `L_pericalcarine`, `L_postcentral`, `L_posteriorcingulate`, `L_precentral`, `L_precuneus`, `L_rostralanteriorcingulate`, `L_rostralmiddlefrontal`, `L_superiorfrontal`, `L_superiorparietal`, `L_superiortemporal`, `L_supramarginal`, `L_transversetemporal`, `L_insula`, `R_caudalanteriorcingulate`, `R_caudalmiddlefrontal`, `R_cuneus`, `R_entorhinal`, `R_fusiform`, `R_inferiorparietal`, `R_inferiortemporal`, `R_isthmuscingulate`, `R_lateraloccipital`, `R_lateralorbitofrontal`, `R_lingual`, `R_medialorbitofrontal`, `R_middletemporal`, `R_parahippocampal`, `R_paracentral`, `R_parsopercularis`, `R_parsorbitalis`, `R_parstriangularis`, `R_pericalcarine`, `R_postcentral`, `R_posteriorcingulate`, `R_precentral`, `R_precuneus`, `R_rostralanteriorcingulate`, `R_rostralmiddlefrontal`, `R_superiorfrontal`, `R_superiorparietal`, `R_superiortemporal`, `R_supramarginal`, `R_transversetemporal`, `R_insula`

### Destrieux

FreeSurfer's aparc.a2009s, with gyri and sulci as separate regions. 148 regions. [Destrieux et al., 2010](https://doi.org/10.1016/j.neuroimage.2010.06.010)

<figure class="yab-one" markdown="span">
![Destrieux, numbered](assets/resources/cortical-destrieux.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='destrieux', views=['left_lateral', 'left_medial'],
                  style='toon', labels=True, label_style='numbers')
```

??? note "the 148 region names of `destrieux`"

    `L_G_and_S_frontomargin`, `L_G_and_S_occipital_inf`, `L_G_and_S_paracentral`, `L_G_and_S_subcentral`, `L_G_and_S_transv_frontopol`, `L_G_and_S_cingul-Ant`, `L_G_and_S_cingul-Mid-Ant`, `L_G_and_S_cingul-Mid-Post`, `L_G_cingul-Post-dorsal`, `L_G_cingul-Post-ventral`, `L_G_cuneus`, `L_G_front_inf-Opercular`, `L_G_front_inf-Orbital`, `L_G_front_inf-Triangul`, `L_G_front_middle`, `L_G_front_sup`, `L_G_Ins_lg_and_S_cent_ins`, `L_G_insular_short`, `L_G_occipital_middle`, `L_G_occipital_sup`, `L_G_oc-temp_lat-fusifor`, `L_G_oc-temp_med-Lingual`, `L_G_oc-temp_med-Parahip`, `L_G_orbital`, `L_G_pariet_inf-Angular`, `L_G_pariet_inf-Supramar`, `L_G_parietal_sup`, `L_G_postcentral`, `L_G_precentral`, `L_G_precuneus`, `L_G_rectus`, `L_G_subcallosal`, `L_G_temp_sup-G_T_transv`, `L_G_temp_sup-Lateral`, `L_G_temp_sup-Plan_polar`, `L_G_temp_sup-Plan_tempo`, `L_G_temporal_inf`, `L_G_temporal_middle`, `L_Lat_Fis-ant-Horizont`, `L_Lat_Fis-ant-Vertical`, `L_Lat_Fis-post`, `L_Pole_occipital`, `L_Pole_temporal`, `L_S_calcarine`, `L_S_central`, `L_S_cingul-Marginalis`, `L_S_circular_insula_ant`, `L_S_circular_insula_inf`, `L_S_circular_insula_sup`, `L_S_collat_transv_ant`, `L_S_collat_transv_post`, `L_S_front_inf`, `L_S_front_middle`, `L_S_front_sup`, `L_S_interm_prim-Jensen`, `L_S_intrapariet_and_P_trans`, `L_S_oc_middle_and_Lunatus`, `L_S_oc_sup_and_transversal`, `L_S_occipital_ant`, `L_S_oc-temp_lat`, `L_S_oc-temp_med_and_Lingual`, `L_S_orbital_lateral`, `L_S_orbital_med-olfact`, `L_S_orbital-H_Shaped`, `L_S_parieto_occipital`, `L_S_pericallosal`, `L_S_postcentral`, `L_S_precentral-inf-part`, `L_S_precentral-sup-part`, `L_S_suborbital`, `L_S_subparietal`, `L_S_temporal_inf`, `L_S_temporal_sup`, `L_S_temporal_transverse`, `R_G_and_S_frontomargin`, `R_G_and_S_occipital_inf`, `R_G_and_S_paracentral`, `R_G_and_S_subcentral`, `R_G_and_S_transv_frontopol`, `R_G_and_S_cingul-Ant`, `R_G_and_S_cingul-Mid-Ant`, `R_G_and_S_cingul-Mid-Post`, `R_G_cingul-Post-dorsal`, `R_G_cingul-Post-ventral`, `R_G_cuneus`, `R_G_front_inf-Opercular`, `R_G_front_inf-Orbital`, `R_G_front_inf-Triangul`, `R_G_front_middle`, `R_G_front_sup`, `R_G_Ins_lg_and_S_cent_ins`, `R_G_insular_short`, `R_G_occipital_middle`, `R_G_occipital_sup`, `R_G_oc-temp_lat-fusifor`, `R_G_oc-temp_med-Lingual`, `R_G_oc-temp_med-Parahip`, `R_G_orbital`, `R_G_pariet_inf-Angular`, `R_G_pariet_inf-Supramar`, `R_G_parietal_sup`, `R_G_postcentral`, `R_G_precentral`, `R_G_precuneus`, `R_G_rectus`, `R_G_subcallosal`, `R_G_temp_sup-G_T_transv`, `R_G_temp_sup-Lateral`, `R_G_temp_sup-Plan_polar`, `R_G_temp_sup-Plan_tempo`, `R_G_temporal_inf`, `R_G_temporal_middle`, `R_Lat_Fis-ant-Horizont`, `R_Lat_Fis-ant-Vertical`, `R_Lat_Fis-post`, `R_Pole_occipital`, `R_Pole_temporal`, `R_S_calcarine`, `R_S_central`, `R_S_cingul-Marginalis`, `R_S_circular_insula_ant`, `R_S_circular_insula_inf`, `R_S_circular_insula_sup`, `R_S_collat_transv_ant`, `R_S_collat_transv_post`, `R_S_front_inf`, `R_S_front_middle`, `R_S_front_sup`, `R_S_interm_prim-Jensen`, `R_S_intrapariet_and_P_trans`, `R_S_oc_middle_and_Lunatus`, `R_S_oc_sup_and_transversal`, `R_S_occipital_ant`, `R_S_oc-temp_lat`, `R_S_oc-temp_med_and_Lingual`, `R_S_orbital_lateral`, `R_S_orbital_med-olfact`, `R_S_orbital-H_Shaped`, `R_S_parieto_occipital`, `R_S_pericallosal`, `R_S_postcentral`, `R_S_precentral-inf-part`, `R_S_precentral-sup-part`, `R_S_suborbital`, `R_S_subparietal`, `R_S_temporal_inf`, `R_S_temporal_sup`, `R_S_temporal_transverse`

### HCP multi-modal (Glasser)

from cortical architecture, function, connectivity and topography. 360 regions. [Glasser et al., 2016](https://doi.org/10.1038/nature18933)

<figure class="yab-one" markdown="span">
![HCP multi-modal (Glasser), numbered](assets/resources/cortical-glasser.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='glasser', views=['left_lateral', 'left_medial'], style='toon',
                  labels=True, label_style='numbers')
```

??? note "the 360 region names of `glasser`"

    `L_V1`, `L_MST`, `L_V6`, `L_V2`, `L_V3`, `L_V4`, `L_V8`, `L_4`, `L_3b`, `L_FEF`, `L_PEF`, `L_55b`, `L_V3A`, `L_RSC`, `L_POS2`, `L_V7`, `L_IPS1`, `L_FFC`, `L_V3B`, `L_LO1`, `L_LO2`, `L_PIT`, `L_MT`, `L_A1`, `L_PSL`, `L_SFL`, `L_PCV`, `L_STV`, `L_7Pm`, `L_7m`, `L_POS1`, `L_23d`, `L_v23ab`, `L_d23ab`, `L_31pv`, `L_5m`, `L_5mv`, `L_23c`, `L_5L`, `L_24dd`, `L_24dv`, `L_7AL`, `L_SCEF`, `L_6ma`, `L_7Am`, `L_7PL`, `L_7PC`, `L_LIPv`, `L_VIP`, `L_MIP`, `L_1`, `L_2`, `L_3a`, `L_6d`, `L_6mp`, `L_6v`, `L_p24pr`, `L_33pr`, `L_a24pr`, `L_p32pr`, `L_a24`, `L_d32`, `L_8BM`, `L_p32`, `L_10r`, `L_47m`, `L_8Av`, `L_8Ad`, `L_9m`, `L_8BL`, `L_9p`, `L_10d`, `L_8C`, `L_44`, `L_45`, `L_47l`, `L_a47r`, `L_6r`, `L_IFJa`, `L_IFJp`, `L_IFSp`, `L_IFSa`, `L_p9-46v`, `L_46`, `L_a9-46v`, `L_9-46d`, `L_9a`, `L_10v`, `L_a10p`, `L_10pp`, `L_11l`, `L_13l`, `L_OFC`, `L_47s`, `L_LIPd`, `L_6a`, `L_i6-8`, `L_s6-8`, `L_43`, `L_OP4`, `L_OP1`, `L_OP2-3`, `L_52`, `L_RI`, `L_PFcm`, `L_PoI2`, `L_TA2`, `L_FOP4`, `L_MI`, `L_Pir`, `L_AVI`, `L_AAIC`, `L_FOP1`, `L_FOP3`, `L_FOP2`, `L_PFt`, `L_AIP`, `L_EC`, `L_PreS`, `L_H`, `L_ProS`, `L_PeEc`, `L_STGa`, `L_PBelt`, `L_A5`, `L_PHA1`, `L_PHA3`, `L_STSda`, `L_STSdp`, `L_STSvp`, `L_TGd`, `L_TE1a`, `L_TE1p`, `L_TE2a`, `L_TF`, `L_TE2p`, `L_PHT`, `L_PH`, `L_TPOJ1`, `L_TPOJ2`, `L_TPOJ3`, `L_DVT`, `L_PGp`, `L_IP2`, `L_IP1`, `L_IP0`, `L_PFop`, `L_PF`, `L_PFm`, `L_PGi`, `L_PGs`, `L_V6A`, `L_VMV1`, `L_VMV3`, `L_PHA2`, `L_V4t`, `L_FST`, `L_V3CD`, `L_LO3`, `L_VMV2`, `L_31pd`, `L_31a`, `L_VVC`, `L_25`, `L_s32`, `L_pOFC`, `L_PoI1`, `L_Ig`, `L_FOP5`, `L_p10p`, `L_p47r`, `L_TGv`, `L_MBelt`, `L_LBelt`, `L_A4`, `L_STSva`, `L_TE1m`, `L_PI`, `L_a32pr`, `L_p24`, `R_V1`, `R_MST`, `R_V6`, `R_V2`, `R_V3`, `R_V4`, `R_V8`, `R_4`, `R_3b`, `R_FEF`, `R_PEF`, `R_55b`, `R_V3A`, `R_RSC`, `R_POS2`, `R_V7`, `R_IPS1`, `R_FFC`, `R_V3B`, `R_LO1`, `R_LO2`, `R_PIT`, `R_MT`, `R_A1`, `R_PSL`, `R_SFL`, `R_PCV`, `R_STV`, `R_7Pm`, `R_7m`, `R_POS1`, `R_23d`, `R_v23ab`, `R_d23ab`, `R_31pv`, `R_5m`, `R_5mv`, `R_23c`, `R_5L`, `R_24dd`, `R_24dv`, `R_7AL`, `R_SCEF`, `R_6ma`, `R_7Am`, `R_7PL`, `R_7PC`, `R_LIPv`, `R_VIP`, `R_MIP`, `R_1`, `R_2`, `R_3a`, `R_6d`, `R_6mp`, `R_6v`, `R_p24pr`, `R_33pr`, `R_a24pr`, `R_p32pr`, `R_a24`, `R_d32`, `R_8BM`, `R_p32`, `R_10r`, `R_47m`, `R_8Av`, `R_8Ad`, `R_9m`, `R_8BL`, `R_9p`, `R_10d`, `R_8C`, `R_44`, `R_45`, `R_47l`, `R_a47r`, `R_6r`, `R_IFJa`, `R_IFJp`, `R_IFSp`, `R_IFSa`, `R_p9-46v`, `R_46`, `R_a9-46v`, `R_9-46d`, `R_9a`, `R_10v`, `R_a10p`, `R_10pp`, `R_11l`, `R_13l`, `R_OFC`, `R_47s`, `R_LIPd`, `R_6a`, `R_i6-8`, `R_s6-8`, `R_43`, `R_OP4`, `R_OP1`, `R_OP2-3`, `R_52`, `R_RI`, `R_PFcm`, `R_PoI2`, `R_TA2`, `R_FOP4`, `R_MI`, `R_Pir`, `R_AVI`, `R_AAIC`, `R_FOP1`, `R_FOP3`, `R_FOP2`, `R_PFt`, `R_AIP`, `R_EC`, `R_PreS`, `R_H`, `R_ProS`, `R_PeEc`, `R_STGa`, `R_PBelt`, `R_A5`, `R_PHA1`, `R_PHA3`, `R_STSda`, `R_STSdp`, `R_STSvp`, `R_TGd`, `R_TE1a`, `R_TE1p`, `R_TE2a`, `R_TF`, `R_TE2p`, `R_PHT`, `R_PH`, `R_TPOJ1`, `R_TPOJ2`, `R_TPOJ3`, `R_DVT`, `R_PGp`, `R_IP2`, `R_IP1`, `R_IP0`, `R_PFop`, `R_PF`, `R_PFm`, `R_PGi`, `R_PGs`, `R_V6A`, `R_VMV1`, `R_VMV3`, `R_PHA2`, `R_V4t`, `R_FST`, `R_V3CD`, `R_LO3`, `R_VMV2`, `R_31pd`, `R_31a`, `R_VVC`, `R_25`, `R_s32`, `R_pOFC`, `R_PoI1`, `R_Ig`, `R_FOP5`, `R_p10p`, `R_p47r`, `R_TGv`, `R_MBelt`, `R_LBelt`, `R_A4`, `R_STSva`, `R_TE1m`, `R_PI`, `R_a32pr`, `R_p24`

### Schaefer

from resting-state fMRI; each name has its network of the 7 Yeo networks, as in `7Networks_LH_Vis_1`. [Schaefer et al., 2018](https://doi.org/10.1093/cercor/bhx179), [Vos de Wael et al., 2020](https://doi.org/10.1038/s42003-020-0794-7)

<figure class="yab-one" markdown="span">
![Schaefer, numbered](assets/resources/cortical-schaefer100.webp){ loading=lazy }
<figcaption><code>atlas='schaefer100'</code>, 100 regions, left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='schaefer100', views=['left_lateral', 'left_medial'],
                  style='toon', labels=True, label_style='numbers')
```

the other scales:

<div class="yab-variants" markdown>

<figure markdown="span">
![Schaefer, schaefer200](assets/resources/s/cortical-schaefer200.webp){ loading=lazy .yab-zoom data-big="../cortical-schaefer200.webp" }
<figcaption><code>atlas='schaefer200'</code>, 200 regions</figcaption>
</figure>

<figure markdown="span">
![Schaefer, schaefer300](assets/resources/s/cortical-schaefer300.webp){ loading=lazy .yab-zoom data-big="../cortical-schaefer300.webp" }
<figcaption><code>atlas='schaefer300'</code>, 300 regions</figcaption>
</figure>

<figure markdown="span">
![Schaefer, schaefer400](assets/resources/s/cortical-schaefer400.webp){ loading=lazy .yab-zoom data-big="../cortical-schaefer400.webp" }
<figcaption><code>atlas='schaefer400'</code>, 400 regions</figcaption>
</figure>

<figure markdown="span">
![Schaefer, schaefer1000](assets/resources/s/cortical-schaefer1000.webp){ loading=lazy .yab-zoom data-big="../cortical-schaefer1000.webp" }
<figcaption><code>atlas='schaefer1000'</code>, 1000 regions</figcaption>
</figure>

</div>

??? note "the 100 region names of `schaefer100`"

    `7Networks_LH_Vis_1`, `7Networks_LH_Vis_2`, `7Networks_LH_Vis_3`, `7Networks_LH_Vis_4`, `7Networks_LH_Vis_5`, `7Networks_LH_Vis_6`, `7Networks_LH_Vis_7`, `7Networks_LH_Vis_8`, `7Networks_LH_Vis_9`, `7Networks_LH_SomMot_1`, `7Networks_LH_SomMot_2`, `7Networks_LH_SomMot_3`, `7Networks_LH_SomMot_4`, `7Networks_LH_SomMot_5`, `7Networks_LH_SomMot_6`, `7Networks_LH_DorsAttn_Post_1`, `7Networks_LH_DorsAttn_Post_2`, `7Networks_LH_DorsAttn_Post_3`, `7Networks_LH_DorsAttn_Post_4`, `7Networks_LH_DorsAttn_Post_5`, `7Networks_LH_DorsAttn_Post_6`, `7Networks_LH_DorsAttn_PrCv_1`, `7Networks_LH_DorsAttn_FEF_1`, `7Networks_LH_SalVentAttn_ParOper_1`, `7Networks_LH_SalVentAttn_FrOperIns_1`, `7Networks_LH_SalVentAttn_FrOperIns_2`, `7Networks_LH_SalVentAttn_PFCl_1`, `7Networks_LH_SalVentAttn_Med_1`, `7Networks_LH_SalVentAttn_Med_2`, `7Networks_LH_SalVentAttn_Med_3`, `7Networks_LH_Limbic_OFC_1`, `7Networks_LH_Limbic_TempPole_1`, `7Networks_LH_Limbic_TempPole_2`, `7Networks_LH_Cont_Par_1`, `7Networks_LH_Cont_PFCl_1`, `7Networks_LH_Cont_pCun_1`, `7Networks_LH_Cont_Cing_1`, `7Networks_LH_Default_Temp_1`, `7Networks_LH_Default_Temp_2`, `7Networks_LH_Default_Par_1`, `7Networks_LH_Default_Par_2`, `7Networks_LH_Default_PFC_1`, `7Networks_LH_Default_PFC_2`, `7Networks_LH_Default_PFC_3`, `7Networks_LH_Default_PFC_4`, `7Networks_LH_Default_PFC_5`, `7Networks_LH_Default_PFC_6`, `7Networks_LH_Default_PFC_7`, `7Networks_LH_Default_pCunPCC_1`, `7Networks_LH_Default_pCunPCC_2`, `7Networks_RH_Vis_1`, `7Networks_RH_Vis_2`, `7Networks_RH_Vis_3`, `7Networks_RH_Vis_4`, `7Networks_RH_Vis_5`, `7Networks_RH_Vis_6`, `7Networks_RH_Vis_7`, `7Networks_RH_Vis_8`, `7Networks_RH_SomMot_1`, `7Networks_RH_SomMot_2`, `7Networks_RH_SomMot_3`, `7Networks_RH_SomMot_4`, `7Networks_RH_SomMot_5`, `7Networks_RH_SomMot_6`, `7Networks_RH_SomMot_7`, `7Networks_RH_SomMot_8`, `7Networks_RH_DorsAttn_Post_1`, `7Networks_RH_DorsAttn_Post_2`, `7Networks_RH_DorsAttn_Post_3`, `7Networks_RH_DorsAttn_Post_4`, `7Networks_RH_DorsAttn_Post_5`, `7Networks_RH_DorsAttn_PrCv_1`, `7Networks_RH_DorsAttn_FEF_1`, `7Networks_RH_SalVentAttn_TempOccPar_1`, `7Networks_RH_SalVentAttn_TempOccPar_2`, `7Networks_RH_SalVentAttn_FrOperIns_1`, `7Networks_RH_SalVentAttn_Med_1`, `7Networks_RH_SalVentAttn_Med_2`, `7Networks_RH_Limbic_OFC_1`, `7Networks_RH_Limbic_TempPole_1`, `7Networks_RH_Cont_Par_1`, `7Networks_RH_Cont_Par_2`, `7Networks_RH_Cont_PFCl_1`, `7Networks_RH_Cont_PFCl_2`, `7Networks_RH_Cont_PFCl_3`, `7Networks_RH_Cont_PFCl_4`, `7Networks_RH_Cont_Cing_1`, `7Networks_RH_Cont_PFCmp_1`, `7Networks_RH_Cont_pCun_1`, `7Networks_RH_Default_Par_1`, `7Networks_RH_Default_Temp_1`, `7Networks_RH_Default_Temp_2`, `7Networks_RH_Default_Temp_3`, `7Networks_RH_Default_PFCv_1`, `7Networks_RH_Default_PFCv_2`, `7Networks_RH_Default_PFCdPFCm_1`, `7Networks_RH_Default_PFCdPFCm_2`, `7Networks_RH_Default_PFCdPFCm_3`, `7Networks_RH_Default_pCunPCC_1`, `7Networks_RH_Default_pCunPCC_2`

??? note "the 200 region names of `schaefer200`"

    `7Networks_LH_Vis_1`, `7Networks_LH_Vis_2`, `7Networks_LH_Vis_3`, `7Networks_LH_Vis_4`, `7Networks_LH_Vis_5`, `7Networks_LH_Vis_6`, `7Networks_LH_Vis_7`, `7Networks_LH_Vis_8`, `7Networks_LH_Vis_9`, `7Networks_LH_Vis_10`, `7Networks_LH_Vis_11`, `7Networks_LH_Vis_12`, `7Networks_LH_Vis_13`, `7Networks_LH_Vis_14`, `7Networks_LH_SomMot_1`, `7Networks_LH_SomMot_2`, `7Networks_LH_SomMot_3`, `7Networks_LH_SomMot_4`, `7Networks_LH_SomMot_5`, `7Networks_LH_SomMot_6`, `7Networks_LH_SomMot_7`, `7Networks_LH_SomMot_8`, `7Networks_LH_SomMot_9`, `7Networks_LH_SomMot_10`, `7Networks_LH_SomMot_11`, `7Networks_LH_SomMot_12`, `7Networks_LH_SomMot_13`, `7Networks_LH_SomMot_14`, `7Networks_LH_SomMot_15`, `7Networks_LH_SomMot_16`, `7Networks_LH_DorsAttn_Post_1`, `7Networks_LH_DorsAttn_Post_2`, `7Networks_LH_DorsAttn_Post_3`, `7Networks_LH_DorsAttn_Post_4`, `7Networks_LH_DorsAttn_Post_5`, `7Networks_LH_DorsAttn_Post_6`, `7Networks_LH_DorsAttn_Post_7`, `7Networks_LH_DorsAttn_Post_8`, `7Networks_LH_DorsAttn_Post_9`, `7Networks_LH_DorsAttn_Post_10`, `7Networks_LH_DorsAttn_FEF_1`, `7Networks_LH_DorsAttn_FEF_2`, `7Networks_LH_DorsAttn_PrCv_1`, `7Networks_LH_SalVentAttn_ParOper_1`, `7Networks_LH_SalVentAttn_ParOper_2`, `7Networks_LH_SalVentAttn_ParOper_3`, `7Networks_LH_SalVentAttn_FrOperIns_1`, `7Networks_LH_SalVentAttn_FrOperIns_2`, `7Networks_LH_SalVentAttn_FrOperIns_3`, `7Networks_LH_SalVentAttn_FrOperIns_4`, `7Networks_LH_SalVentAttn_PFCl_1`, `7Networks_LH_SalVentAttn_Med_1`, `7Networks_LH_SalVentAttn_Med_2`, `7Networks_LH_SalVentAttn_Med_3`, `7Networks_LH_Limbic_OFC_1`, `7Networks_LH_Limbic_OFC_2`, `7Networks_LH_Limbic_TempPole_1`, `7Networks_LH_Limbic_TempPole_2`, `7Networks_LH_Limbic_TempPole_3`, `7Networks_LH_Limbic_TempPole_4`, `7Networks_LH_Cont_Par_1`, `7Networks_LH_Cont_Par_2`, `7Networks_LH_Cont_Par_3`, `7Networks_LH_Cont_Temp_1`, `7Networks_LH_Cont_OFC_1`, `7Networks_LH_Cont_PFCl_1`, `7Networks_LH_Cont_PFCl_2`, `7Networks_LH_Cont_PFCl_3`, `7Networks_LH_Cont_PFCl_4`, `7Networks_LH_Cont_PFCl_5`, `7Networks_LH_Cont_pCun_1`, `7Networks_LH_Cont_Cing_1`, `7Networks_LH_Cont_Cing_2`, `7Networks_LH_Default_Temp_1`, `7Networks_LH_Default_Temp_2`, `7Networks_LH_Default_Temp_3`, `7Networks_LH_Default_Temp_4`, `7Networks_LH_Default_Temp_5`, `7Networks_LH_Default_Par_1`, `7Networks_LH_Default_Par_2`, `7Networks_LH_Default_Par_3`, `7Networks_LH_Default_Par_4`, `7Networks_LH_Default_PFC_1`, `7Networks_LH_Default_PFC_2`, `7Networks_LH_Default_PFC_3`, `7Networks_LH_Default_PFC_4`, `7Networks_LH_Default_PFC_5`, `7Networks_LH_Default_PFC_6`, `7Networks_LH_Default_PFC_7`, `7Networks_LH_Default_PFC_8`, `7Networks_LH_Default_PFC_9`, `7Networks_LH_Default_PFC_10`, `7Networks_LH_Default_PFC_11`, `7Networks_LH_Default_PFC_12`, `7Networks_LH_Default_PFC_13`, `7Networks_LH_Default_pCunPCC_1`, `7Networks_LH_Default_pCunPCC_2`, `7Networks_LH_Default_pCunPCC_3`, `7Networks_LH_Default_pCunPCC_4`, `7Networks_LH_Default_PHC_1`, `7Networks_RH_Vis_1`, `7Networks_RH_Vis_2`, `7Networks_RH_Vis_3`, `7Networks_RH_Vis_4`, `7Networks_RH_Vis_5`, `7Networks_RH_Vis_6`, `7Networks_RH_Vis_7`, `7Networks_RH_Vis_8`, `7Networks_RH_Vis_9`, `7Networks_RH_Vis_10`, `7Networks_RH_Vis_11`, `7Networks_RH_Vis_12`, `7Networks_RH_Vis_13`, `7Networks_RH_Vis_14`, `7Networks_RH_Vis_15`, `7Networks_RH_SomMot_1`, `7Networks_RH_SomMot_2`, `7Networks_RH_SomMot_3`, `7Networks_RH_SomMot_4`, `7Networks_RH_SomMot_5`, `7Networks_RH_SomMot_6`, `7Networks_RH_SomMot_7`, `7Networks_RH_SomMot_8`, `7Networks_RH_SomMot_9`, `7Networks_RH_SomMot_10`, `7Networks_RH_SomMot_11`, `7Networks_RH_SomMot_12`, `7Networks_RH_SomMot_13`, `7Networks_RH_SomMot_14`, `7Networks_RH_SomMot_15`, `7Networks_RH_SomMot_16`, `7Networks_RH_SomMot_17`, `7Networks_RH_SomMot_18`, `7Networks_RH_SomMot_19`, `7Networks_RH_DorsAttn_Post_1`, `7Networks_RH_DorsAttn_Post_2`, `7Networks_RH_DorsAttn_Post_3`, `7Networks_RH_DorsAttn_Post_4`, `7Networks_RH_DorsAttn_Post_5`, `7Networks_RH_DorsAttn_Post_6`, `7Networks_RH_DorsAttn_Post_7`, `7Networks_RH_DorsAttn_Post_8`, `7Networks_RH_DorsAttn_Post_9`, `7Networks_RH_DorsAttn_Post_10`, `7Networks_RH_DorsAttn_FEF_1`, `7Networks_RH_DorsAttn_FEF_2`, `7Networks_RH_DorsAttn_PrCv_1`, `7Networks_RH_SalVentAttn_TempOccPar_1`, `7Networks_RH_SalVentAttn_TempOccPar_2`, `7Networks_RH_SalVentAttn_TempOccPar_3`, `7Networks_RH_SalVentAttn_PrC_1`, `7Networks_RH_SalVentAttn_FrOperIns_1`, `7Networks_RH_SalVentAttn_FrOperIns_2`, `7Networks_RH_SalVentAttn_FrOperIns_3`, `7Networks_RH_SalVentAttn_FrOperIns_4`, `7Networks_RH_SalVentAttn_Med_1`, `7Networks_RH_SalVentAttn_Med_2`, `7Networks_RH_SalVentAttn_Med_3`, `7Networks_RH_Limbic_OFC_1`, `7Networks_RH_Limbic_OFC_2`, `7Networks_RH_Limbic_OFC_3`, `7Networks_RH_Limbic_TempPole_1`, `7Networks_RH_Limbic_TempPole_2`, `7Networks_RH_Limbic_TempPole_3`, `7Networks_RH_Cont_Par_1`, `7Networks_RH_Cont_Par_2`, `7Networks_RH_Cont_Par_3`, `7Networks_RH_Cont_Temp_1`, `7Networks_RH_Cont_PFCv_1`, `7Networks_RH_Cont_PFCl_1`, `7Networks_RH_Cont_PFCl_2`, `7Networks_RH_Cont_PFCl_3`, `7Networks_RH_Cont_PFCl_4`, `7Networks_RH_Cont_PFCl_5`, `7Networks_RH_Cont_PFCl_6`, `7Networks_RH_Cont_PFCl_7`, `7Networks_RH_Cont_pCun_1`, `7Networks_RH_Cont_Cing_1`, `7Networks_RH_Cont_Cing_2`, `7Networks_RH_Cont_PFCmp_1`, `7Networks_RH_Cont_PFCmp_2`, `7Networks_RH_Default_Par_1`, `7Networks_RH_Default_Par_2`, `7Networks_RH_Default_Par_3`, `7Networks_RH_Default_Temp_1`, `7Networks_RH_Default_Temp_2`, `7Networks_RH_Default_Temp_3`, `7Networks_RH_Default_Temp_4`, `7Networks_RH_Default_Temp_5`, `7Networks_RH_Default_PFCv_1`, `7Networks_RH_Default_PFCdPFCm_1`, `7Networks_RH_Default_PFCdPFCm_2`, `7Networks_RH_Default_PFCdPFCm_3`, `7Networks_RH_Default_PFCdPFCm_4`, `7Networks_RH_Default_PFCdPFCm_5`, `7Networks_RH_Default_PFCdPFCm_6`, `7Networks_RH_Default_PFCdPFCm_7`, `7Networks_RH_Default_pCunPCC_1`, `7Networks_RH_Default_pCunPCC_2`, `7Networks_RH_Default_pCunPCC_3`

??? note "the 300 region names of `schaefer300`"

    `7Networks_LH_Vis_1`, `7Networks_LH_Vis_2`, `7Networks_LH_Vis_3`, `7Networks_LH_Vis_4`, `7Networks_LH_Vis_5`, `7Networks_LH_Vis_6`, `7Networks_LH_Vis_7`, `7Networks_LH_Vis_8`, `7Networks_LH_Vis_9`, `7Networks_LH_Vis_10`, `7Networks_LH_Vis_11`, `7Networks_LH_Vis_12`, `7Networks_LH_Vis_13`, `7Networks_LH_Vis_14`, `7Networks_LH_Vis_15`, `7Networks_LH_Vis_16`, `7Networks_LH_Vis_17`, `7Networks_LH_Vis_18`, `7Networks_LH_Vis_19`, `7Networks_LH_Vis_20`, `7Networks_LH_Vis_21`, `7Networks_LH_Vis_22`, `7Networks_LH_Vis_23`, `7Networks_LH_Vis_24`, `7Networks_LH_SomMot_1`, `7Networks_LH_SomMot_2`, `7Networks_LH_SomMot_3`, `7Networks_LH_SomMot_4`, `7Networks_LH_SomMot_5`, `7Networks_LH_SomMot_6`, `7Networks_LH_SomMot_7`, `7Networks_LH_SomMot_8`, `7Networks_LH_SomMot_9`, `7Networks_LH_SomMot_10`, `7Networks_LH_SomMot_11`, `7Networks_LH_SomMot_12`, `7Networks_LH_SomMot_13`, `7Networks_LH_SomMot_14`, `7Networks_LH_SomMot_15`, `7Networks_LH_SomMot_16`, `7Networks_LH_SomMot_17`, `7Networks_LH_SomMot_18`, `7Networks_LH_SomMot_19`, `7Networks_LH_SomMot_20`, `7Networks_LH_SomMot_21`, `7Networks_LH_SomMot_22`, `7Networks_LH_SomMot_23`, `7Networks_LH_SomMot_24`, `7Networks_LH_SomMot_25`, `7Networks_LH_SomMot_26`, `7Networks_LH_SomMot_27`, `7Networks_LH_SomMot_28`, `7Networks_LH_SomMot_29`, `7Networks_LH_DorsAttn_Post_1`, `7Networks_LH_DorsAttn_Post_2`, `7Networks_LH_DorsAttn_Post_3`, `7Networks_LH_DorsAttn_Post_4`, `7Networks_LH_DorsAttn_Post_5`, `7Networks_LH_DorsAttn_Post_6`, `7Networks_LH_DorsAttn_Post_7`, `7Networks_LH_DorsAttn_Post_8`, `7Networks_LH_DorsAttn_Post_9`, `7Networks_LH_DorsAttn_Post_10`, `7Networks_LH_DorsAttn_Post_11`, `7Networks_LH_DorsAttn_Post_12`, `7Networks_LH_DorsAttn_FEF_1`, `7Networks_LH_DorsAttn_FEF_2`, `7Networks_LH_DorsAttn_FEF_3`, `7Networks_LH_DorsAttn_PrCv_1`, `7Networks_LH_SalVentAttn_ParOper_1`, `7Networks_LH_SalVentAttn_ParOper_2`, `7Networks_LH_SalVentAttn_ParOper_3`, `7Networks_LH_SalVentAttn_TempOcc_1`, `7Networks_LH_SalVentAttn_FrOperIns_1`, `7Networks_LH_SalVentAttn_FrOperIns_2`, `7Networks_LH_SalVentAttn_FrOperIns_3`, `7Networks_LH_SalVentAttn_FrOperIns_4`, `7Networks_LH_SalVentAttn_FrOperIns_5`, `7Networks_LH_SalVentAttn_FrOperIns_6`, `7Networks_LH_SalVentAttn_FrOperIns_7`, `7Networks_LH_SalVentAttn_PFCl_1`, `7Networks_LH_SalVentAttn_Med_1`, `7Networks_LH_SalVentAttn_Med_2`, `7Networks_LH_SalVentAttn_Med_3`, `7Networks_LH_SalVentAttn_Med_4`, `7Networks_LH_Limbic_OFC_1`, `7Networks_LH_Limbic_OFC_2`, `7Networks_LH_Limbic_OFC_3`, `7Networks_LH_Limbic_TempPole_1`, `7Networks_LH_Limbic_TempPole_2`, `7Networks_LH_Limbic_TempPole_3`, `7Networks_LH_Limbic_TempPole_4`, `7Networks_LH_Limbic_TempPole_5`, `7Networks_LH_Limbic_TempPole_6`, `7Networks_LH_Limbic_TempPole_7`, `7Networks_LH_Cont_Par_1`, `7Networks_LH_Cont_Par_2`, `7Networks_LH_Cont_Par_3`, `7Networks_LH_Cont_Par_4`, `7Networks_LH_Cont_Temp_1`, `7Networks_LH_Cont_OFC_1`, `7Networks_LH_Cont_PFCl_1`, `7Networks_LH_Cont_PFCl_2`, `7Networks_LH_Cont_PFCl_3`, `7Networks_LH_Cont_PFCl_4`, `7Networks_LH_Cont_PFCl_5`, `7Networks_LH_Cont_PFCl_6`, `7Networks_LH_Cont_pCun_1`, `7Networks_LH_Cont_pCun_2`, `7Networks_LH_Cont_Cing_1`, `7Networks_LH_Cont_Cing_2`, `7Networks_LH_Cont_PFCmp_1`, `7Networks_LH_Default_Temp_1`, `7Networks_LH_Default_Temp_2`, `7Networks_LH_Default_Temp_3`, `7Networks_LH_Default_Temp_4`, `7Networks_LH_Default_Temp_5`, `7Networks_LH_Default_Temp_6`, `7Networks_LH_Default_Temp_7`, `7Networks_LH_Default_Temp_8`, `7Networks_LH_Default_Par_1`, `7Networks_LH_Default_Par_2`, `7Networks_LH_Default_Par_3`, `7Networks_LH_Default_Par_4`, `7Networks_LH_Default_PFC_1`, `7Networks_LH_Default_PFC_2`, `7Networks_LH_Default_PFC_3`, `7Networks_LH_Default_PFC_4`, `7Networks_LH_Default_PFC_5`, `7Networks_LH_Default_PFC_6`, `7Networks_LH_Default_PFC_7`, `7Networks_LH_Default_PFC_8`, `7Networks_LH_Default_PFC_9`, `7Networks_LH_Default_PFC_10`, `7Networks_LH_Default_PFC_11`, `7Networks_LH_Default_PFC_12`, `7Networks_LH_Default_PFC_13`, `7Networks_LH_Default_PFC_14`, `7Networks_LH_Default_PFC_15`, `7Networks_LH_Default_PFC_16`, `7Networks_LH_Default_PFC_17`, `7Networks_LH_Default_PFC_18`, `7Networks_LH_Default_pCunPCC_1`, `7Networks_LH_Default_pCunPCC_2`, `7Networks_LH_Default_pCunPCC_3`, `7Networks_LH_Default_pCunPCC_4`, `7Networks_LH_Default_pCunPCC_5`, `7Networks_LH_Default_pCunPCC_6`, `7Networks_LH_Default_pCunPCC_7`, `7Networks_LH_Default_pCunPCC_8`, `7Networks_RH_Vis_1`, `7Networks_RH_Vis_2`, `7Networks_RH_Vis_3`, `7Networks_RH_Vis_4`, `7Networks_RH_Vis_5`, `7Networks_RH_Vis_6`, `7Networks_RH_Vis_7`, `7Networks_RH_Vis_8`, `7Networks_RH_Vis_9`, `7Networks_RH_Vis_10`, `7Networks_RH_Vis_11`, `7Networks_RH_Vis_12`, `7Networks_RH_Vis_13`, `7Networks_RH_Vis_14`, `7Networks_RH_Vis_15`, `7Networks_RH_Vis_16`, `7Networks_RH_Vis_17`, `7Networks_RH_Vis_18`, `7Networks_RH_Vis_19`, `7Networks_RH_Vis_20`, `7Networks_RH_Vis_21`, `7Networks_RH_Vis_22`, `7Networks_RH_Vis_23`, `7Networks_RH_SomMot_1`, `7Networks_RH_SomMot_2`, `7Networks_RH_SomMot_3`, `7Networks_RH_SomMot_4`, `7Networks_RH_SomMot_5`, `7Networks_RH_SomMot_6`, `7Networks_RH_SomMot_7`, `7Networks_RH_SomMot_8`, `7Networks_RH_SomMot_9`, `7Networks_RH_SomMot_10`, `7Networks_RH_SomMot_11`, `7Networks_RH_SomMot_12`, `7Networks_RH_SomMot_13`, `7Networks_RH_SomMot_14`, `7Networks_RH_SomMot_15`, `7Networks_RH_SomMot_16`, `7Networks_RH_SomMot_17`, `7Networks_RH_SomMot_18`, `7Networks_RH_SomMot_19`, `7Networks_RH_SomMot_20`, `7Networks_RH_SomMot_21`, `7Networks_RH_SomMot_22`, `7Networks_RH_SomMot_23`, `7Networks_RH_SomMot_24`, `7Networks_RH_SomMot_25`, `7Networks_RH_SomMot_26`, `7Networks_RH_SomMot_27`, `7Networks_RH_SomMot_28`, `7Networks_RH_DorsAttn_Post_1`, `7Networks_RH_DorsAttn_Post_2`, `7Networks_RH_DorsAttn_Post_3`, `7Networks_RH_DorsAttn_Post_4`, `7Networks_RH_DorsAttn_Post_5`, `7Networks_RH_DorsAttn_Post_6`, `7Networks_RH_DorsAttn_Post_7`, `7Networks_RH_DorsAttn_Post_8`, `7Networks_RH_DorsAttn_Post_9`, `7Networks_RH_DorsAttn_Post_10`, `7Networks_RH_DorsAttn_Post_11`, `7Networks_RH_DorsAttn_Post_12`, `7Networks_RH_DorsAttn_Post_13`, `7Networks_RH_DorsAttn_Post_14`, `7Networks_RH_DorsAttn_FEF_1`, `7Networks_RH_DorsAttn_FEF_2`, `7Networks_RH_DorsAttn_FEF_3`, `7Networks_RH_DorsAttn_PrCv_1`, `7Networks_RH_SalVentAttn_TempOccPar_1`, `7Networks_RH_SalVentAttn_TempOccPar_2`, `7Networks_RH_SalVentAttn_TempOccPar_3`, `7Networks_RH_SalVentAttn_TempOccPar_4`, `7Networks_RH_SalVentAttn_TempOccPar_5`, `7Networks_RH_SalVentAttn_PrC_1`, `7Networks_RH_SalVentAttn_FrOperIns_1`, `7Networks_RH_SalVentAttn_FrOperIns_2`, `7Networks_RH_SalVentAttn_FrOperIns_3`, `7Networks_RH_SalVentAttn_FrOperIns_4`, `7Networks_RH_SalVentAttn_FrOperIns_5`, `7Networks_RH_SalVentAttn_FrOperIns_6`, `7Networks_RH_SalVentAttn_Med_1`, `7Networks_RH_SalVentAttn_Med_2`, `7Networks_RH_SalVentAttn_Med_3`, `7Networks_RH_SalVentAttn_Med_4`, `7Networks_RH_SalVentAttn_Med_5`, `7Networks_RH_SalVentAttn_Med_6`, `7Networks_RH_Limbic_OFC_1`, `7Networks_RH_Limbic_OFC_2`, `7Networks_RH_Limbic_OFC_3`, `7Networks_RH_Limbic_OFC_4`, `7Networks_RH_Limbic_TempPole_1`, `7Networks_RH_Limbic_TempPole_2`, `7Networks_RH_Limbic_TempPole_3`, `7Networks_RH_Limbic_TempPole_4`, `7Networks_RH_Limbic_TempPole_5`, `7Networks_RH_Limbic_TempPole_6`, `7Networks_RH_Cont_Par_1`, `7Networks_RH_Cont_Par_2`, `7Networks_RH_Cont_Par_3`, `7Networks_RH_Cont_Temp_1`, `7Networks_RH_Cont_PFCv_1`, `7Networks_RH_Cont_PFCl_1`, `7Networks_RH_Cont_PFCl_2`, `7Networks_RH_Cont_PFCl_3`, `7Networks_RH_Cont_PFCl_4`, `7Networks_RH_Cont_PFCl_5`, `7Networks_RH_Cont_PFCl_6`, `7Networks_RH_Cont_PFCl_7`, `7Networks_RH_Cont_PFCl_8`, `7Networks_RH_Cont_PFCl_9`, `7Networks_RH_Cont_PFCl_10`, `7Networks_RH_Cont_PFCl_11`, `7Networks_RH_Cont_PFCl_12`, `7Networks_RH_Cont_pCun_1`, `7Networks_RH_Cont_pCun_2`, `7Networks_RH_Cont_Cing_1`, `7Networks_RH_Cont_Cing_2`, `7Networks_RH_Cont_PFCmp_1`, `7Networks_RH_Cont_PFCmp_2`, `7Networks_RH_Default_Par_1`, `7Networks_RH_Default_Par_2`, `7Networks_RH_Default_Par_3`, `7Networks_RH_Default_Par_4`, `7Networks_RH_Default_Par_5`, `7Networks_RH_Default_Temp_1`, `7Networks_RH_Default_Temp_2`, `7Networks_RH_Default_Temp_3`, `7Networks_RH_Default_Temp_4`, `7Networks_RH_Default_Temp_5`, `7Networks_RH_Default_Temp_6`, `7Networks_RH_Default_PFCv_1`, `7Networks_RH_Default_PFCv_2`, `7Networks_RH_Default_PFCv_3`, `7Networks_RH_Default_PFCdPFCm_1`, `7Networks_RH_Default_PFCdPFCm_2`, `7Networks_RH_Default_PFCdPFCm_3`, `7Networks_RH_Default_PFCdPFCm_4`, `7Networks_RH_Default_PFCdPFCm_5`, `7Networks_RH_Default_PFCdPFCm_6`, `7Networks_RH_Default_PFCdPFCm_7`, `7Networks_RH_Default_PFCdPFCm_8`, `7Networks_RH_Default_PFCdPFCm_9`, `7Networks_RH_Default_PFCdPFCm_10`, `7Networks_RH_Default_pCunPCC_1`, `7Networks_RH_Default_pCunPCC_2`, `7Networks_RH_Default_pCunPCC_3`, `7Networks_RH_Default_pCunPCC_4`, `7Networks_RH_Default_pCunPCC_5`, `7Networks_RH_Default_pCunPCC_6`

??? note "the 400 region names of `schaefer400`"

    `7Networks_LH_Vis_1`, `7Networks_LH_Vis_2`, `7Networks_LH_Vis_3`, `7Networks_LH_Vis_4`, `7Networks_LH_Vis_5`, `7Networks_LH_Vis_6`, `7Networks_LH_Vis_7`, `7Networks_LH_Vis_8`, `7Networks_LH_Vis_9`, `7Networks_LH_Vis_10`, `7Networks_LH_Vis_11`, `7Networks_LH_Vis_12`, `7Networks_LH_Vis_13`, `7Networks_LH_Vis_14`, `7Networks_LH_Vis_15`, `7Networks_LH_Vis_16`, `7Networks_LH_Vis_17`, `7Networks_LH_Vis_18`, `7Networks_LH_Vis_19`, `7Networks_LH_Vis_20`, `7Networks_LH_Vis_21`, `7Networks_LH_Vis_22`, `7Networks_LH_Vis_23`, `7Networks_LH_Vis_24`, `7Networks_LH_Vis_25`, `7Networks_LH_Vis_26`, `7Networks_LH_Vis_27`, `7Networks_LH_Vis_28`, `7Networks_LH_Vis_29`, `7Networks_LH_Vis_30`, `7Networks_LH_Vis_31`, `7Networks_LH_SomMot_1`, `7Networks_LH_SomMot_2`, `7Networks_LH_SomMot_3`, `7Networks_LH_SomMot_4`, `7Networks_LH_SomMot_5`, `7Networks_LH_SomMot_6`, `7Networks_LH_SomMot_7`, `7Networks_LH_SomMot_8`, `7Networks_LH_SomMot_9`, `7Networks_LH_SomMot_10`, `7Networks_LH_SomMot_11`, `7Networks_LH_SomMot_12`, `7Networks_LH_SomMot_13`, `7Networks_LH_SomMot_14`, `7Networks_LH_SomMot_15`, `7Networks_LH_SomMot_16`, `7Networks_LH_SomMot_17`, `7Networks_LH_SomMot_18`, `7Networks_LH_SomMot_19`, `7Networks_LH_SomMot_20`, `7Networks_LH_SomMot_21`, `7Networks_LH_SomMot_22`, `7Networks_LH_SomMot_23`, `7Networks_LH_SomMot_24`, `7Networks_LH_SomMot_25`, `7Networks_LH_SomMot_26`, `7Networks_LH_SomMot_27`, `7Networks_LH_SomMot_28`, `7Networks_LH_SomMot_29`, `7Networks_LH_SomMot_30`, `7Networks_LH_SomMot_31`, `7Networks_LH_SomMot_32`, `7Networks_LH_SomMot_33`, `7Networks_LH_SomMot_34`, `7Networks_LH_SomMot_35`, `7Networks_LH_SomMot_36`, `7Networks_LH_SomMot_37`, `7Networks_LH_DorsAttn_Post_1`, `7Networks_LH_DorsAttn_Post_2`, `7Networks_LH_DorsAttn_Post_3`, `7Networks_LH_DorsAttn_Post_4`, `7Networks_LH_DorsAttn_Post_5`, `7Networks_LH_DorsAttn_Post_6`, `7Networks_LH_DorsAttn_Post_7`, `7Networks_LH_DorsAttn_Post_8`, `7Networks_LH_DorsAttn_Post_9`, `7Networks_LH_DorsAttn_Post_10`, `7Networks_LH_DorsAttn_Post_11`, `7Networks_LH_DorsAttn_Post_12`, `7Networks_LH_DorsAttn_Post_13`, `7Networks_LH_DorsAttn_Post_14`, `7Networks_LH_DorsAttn_Post_15`, `7Networks_LH_DorsAttn_Post_16`, `7Networks_LH_DorsAttn_Post_17`, `7Networks_LH_DorsAttn_FEF_1`, `7Networks_LH_DorsAttn_FEF_2`, `7Networks_LH_DorsAttn_FEF_3`, `7Networks_LH_DorsAttn_FEF_4`, `7Networks_LH_DorsAttn_PrCv_1`, `7Networks_LH_DorsAttn_PrCv_2`, `7Networks_LH_SalVentAttn_ParOper_1`, `7Networks_LH_SalVentAttn_ParOper_2`, `7Networks_LH_SalVentAttn_ParOper_3`, `7Networks_LH_SalVentAttn_ParOper_4`, `7Networks_LH_SalVentAttn_TempOcc_1`, `7Networks_LH_SalVentAttn_FrOperIns_1`, `7Networks_LH_SalVentAttn_FrOperIns_2`, `7Networks_LH_SalVentAttn_FrOperIns_3`, `7Networks_LH_SalVentAttn_FrOperIns_4`, `7Networks_LH_SalVentAttn_FrOperIns_5`, `7Networks_LH_SalVentAttn_FrOperIns_6`, `7Networks_LH_SalVentAttn_FrOperIns_7`, `7Networks_LH_SalVentAttn_FrOperIns_8`, `7Networks_LH_SalVentAttn_FrOperIns_9`, `7Networks_LH_SalVentAttn_PFCl_1`, `7Networks_LH_SalVentAttn_Med_1`, `7Networks_LH_SalVentAttn_Med_2`, `7Networks_LH_SalVentAttn_Med_3`, `7Networks_LH_SalVentAttn_Med_4`, `7Networks_LH_SalVentAttn_Med_5`, `7Networks_LH_SalVentAttn_Med_6`, `7Networks_LH_SalVentAttn_Med_7`, `7Networks_LH_Limbic_OFC_1`, `7Networks_LH_Limbic_OFC_2`, `7Networks_LH_Limbic_OFC_3`, `7Networks_LH_Limbic_OFC_4`, `7Networks_LH_Limbic_OFC_5`, `7Networks_LH_Limbic_TempPole_1`, `7Networks_LH_Limbic_TempPole_2`, `7Networks_LH_Limbic_TempPole_3`, `7Networks_LH_Limbic_TempPole_4`, `7Networks_LH_Limbic_TempPole_5`, `7Networks_LH_Limbic_TempPole_6`, `7Networks_LH_Limbic_TempPole_7`, `7Networks_LH_Limbic_TempPole_8`, `7Networks_LH_Cont_Par_1`, `7Networks_LH_Cont_Par_2`, `7Networks_LH_Cont_Par_3`, `7Networks_LH_Cont_Par_4`, `7Networks_LH_Cont_Par_5`, `7Networks_LH_Cont_Par_6`, `7Networks_LH_Cont_Temp_1`, `7Networks_LH_Cont_OFC_1`, `7Networks_LH_Cont_PFCl_1`, `7Networks_LH_Cont_PFCl_2`, `7Networks_LH_Cont_PFCl_3`, `7Networks_LH_Cont_PFCl_4`, `7Networks_LH_Cont_PFCl_5`, `7Networks_LH_Cont_PFCl_6`, `7Networks_LH_Cont_PFCl_7`, `7Networks_LH_Cont_PFCl_8`, `7Networks_LH_Cont_PFCv_1`, `7Networks_LH_Cont_pCun_1`, `7Networks_LH_Cont_pCun_2`, `7Networks_LH_Cont_Cing_1`, `7Networks_LH_Cont_Cing_2`, `7Networks_LH_Cont_PFCmp_1`, `7Networks_LH_Default_Temp_1`, `7Networks_LH_Default_Temp_2`, `7Networks_LH_Default_Temp_3`, `7Networks_LH_Default_Temp_4`, `7Networks_LH_Default_Temp_5`, `7Networks_LH_Default_Temp_6`, `7Networks_LH_Default_Temp_7`, `7Networks_LH_Default_Temp_8`, `7Networks_LH_Default_Temp_9`, `7Networks_LH_Default_Temp_10`, `7Networks_LH_Default_Par_1`, `7Networks_LH_Default_Par_2`, `7Networks_LH_Default_Par_3`, `7Networks_LH_Default_Par_4`, `7Networks_LH_Default_Par_5`, `7Networks_LH_Default_Par_6`, `7Networks_LH_Default_Par_7`, `7Networks_LH_Default_PFC_1`, `7Networks_LH_Default_PFC_2`, `7Networks_LH_Default_PFC_3`, `7Networks_LH_Default_PFC_4`, `7Networks_LH_Default_PFC_5`, `7Networks_LH_Default_PFC_6`, `7Networks_LH_Default_PFC_7`, `7Networks_LH_Default_PFC_8`, `7Networks_LH_Default_PFC_9`, `7Networks_LH_Default_PFC_10`, `7Networks_LH_Default_PFC_11`, `7Networks_LH_Default_PFC_12`, `7Networks_LH_Default_PFC_13`, `7Networks_LH_Default_PFC_14`, `7Networks_LH_Default_PFC_15`, `7Networks_LH_Default_PFC_16`, `7Networks_LH_Default_PFC_17`, `7Networks_LH_Default_PFC_18`, `7Networks_LH_Default_PFC_19`, `7Networks_LH_Default_PFC_20`, `7Networks_LH_Default_PFC_21`, `7Networks_LH_Default_PFC_22`, `7Networks_LH_Default_PFC_23`, `7Networks_LH_Default_PFC_24`, `7Networks_LH_Default_pCunPCC_1`, `7Networks_LH_Default_pCunPCC_2`, `7Networks_LH_Default_pCunPCC_3`, `7Networks_LH_Default_pCunPCC_4`, `7Networks_LH_Default_pCunPCC_5`, `7Networks_LH_Default_pCunPCC_6`, `7Networks_LH_Default_pCunPCC_7`, `7Networks_LH_Default_pCunPCC_8`, `7Networks_LH_Default_pCunPCC_9`, `7Networks_LH_Default_pCunPCC_10`, `7Networks_LH_Default_pCunPCC_11`, `7Networks_RH_Vis_1`, `7Networks_RH_Vis_2`, `7Networks_RH_Vis_3`, `7Networks_RH_Vis_4`, `7Networks_RH_Vis_5`, `7Networks_RH_Vis_6`, `7Networks_RH_Vis_7`, `7Networks_RH_Vis_8`, `7Networks_RH_Vis_9`, `7Networks_RH_Vis_10`, `7Networks_RH_Vis_11`, `7Networks_RH_Vis_12`, `7Networks_RH_Vis_13`, `7Networks_RH_Vis_14`, `7Networks_RH_Vis_15`, `7Networks_RH_Vis_16`, `7Networks_RH_Vis_17`, `7Networks_RH_Vis_18`, `7Networks_RH_Vis_19`, `7Networks_RH_Vis_20`, `7Networks_RH_Vis_21`, `7Networks_RH_Vis_22`, `7Networks_RH_Vis_23`, `7Networks_RH_Vis_24`, `7Networks_RH_Vis_25`, `7Networks_RH_Vis_26`, `7Networks_RH_Vis_27`, `7Networks_RH_Vis_28`, `7Networks_RH_Vis_29`, `7Networks_RH_Vis_30`, `7Networks_RH_SomMot_1`, `7Networks_RH_SomMot_2`, `7Networks_RH_SomMot_3`, `7Networks_RH_SomMot_4`, `7Networks_RH_SomMot_5`, `7Networks_RH_SomMot_6`, `7Networks_RH_SomMot_7`, `7Networks_RH_SomMot_8`, `7Networks_RH_SomMot_9`, `7Networks_RH_SomMot_10`, `7Networks_RH_SomMot_11`, `7Networks_RH_SomMot_12`, `7Networks_RH_SomMot_13`, `7Networks_RH_SomMot_14`, `7Networks_RH_SomMot_15`, `7Networks_RH_SomMot_16`, `7Networks_RH_SomMot_17`, `7Networks_RH_SomMot_18`, `7Networks_RH_SomMot_19`, `7Networks_RH_SomMot_20`, `7Networks_RH_SomMot_21`, `7Networks_RH_SomMot_22`, `7Networks_RH_SomMot_23`, `7Networks_RH_SomMot_24`, `7Networks_RH_SomMot_25`, `7Networks_RH_SomMot_26`, `7Networks_RH_SomMot_27`, `7Networks_RH_SomMot_28`, `7Networks_RH_SomMot_29`, `7Networks_RH_SomMot_30`, `7Networks_RH_SomMot_31`, `7Networks_RH_SomMot_32`, `7Networks_RH_SomMot_33`, `7Networks_RH_SomMot_34`, `7Networks_RH_SomMot_35`, `7Networks_RH_SomMot_36`, `7Networks_RH_SomMot_37`, `7Networks_RH_SomMot_38`, `7Networks_RH_SomMot_39`, `7Networks_RH_SomMot_40`, `7Networks_RH_DorsAttn_Post_1`, `7Networks_RH_DorsAttn_Post_2`, `7Networks_RH_DorsAttn_Post_3`, `7Networks_RH_DorsAttn_Post_4`, `7Networks_RH_DorsAttn_Post_5`, `7Networks_RH_DorsAttn_Post_6`, `7Networks_RH_DorsAttn_Post_7`, `7Networks_RH_DorsAttn_Post_8`, `7Networks_RH_DorsAttn_Post_9`, `7Networks_RH_DorsAttn_Post_10`, `7Networks_RH_DorsAttn_Post_11`, `7Networks_RH_DorsAttn_Post_12`, `7Networks_RH_DorsAttn_Post_13`, `7Networks_RH_DorsAttn_Post_14`, `7Networks_RH_DorsAttn_Post_15`, `7Networks_RH_DorsAttn_Post_16`, `7Networks_RH_DorsAttn_Post_17`, `7Networks_RH_DorsAttn_Post_18`, `7Networks_RH_DorsAttn_Post_19`, `7Networks_RH_DorsAttn_FEF_1`, `7Networks_RH_DorsAttn_FEF_2`, `7Networks_RH_DorsAttn_FEF_3`, `7Networks_RH_DorsAttn_PrCv_1`, `7Networks_RH_SalVentAttn_TempOccPar_1`, `7Networks_RH_SalVentAttn_TempOccPar_2`, `7Networks_RH_SalVentAttn_TempOccPar_3`, `7Networks_RH_SalVentAttn_TempOccPar_4`, `7Networks_RH_SalVentAttn_TempOccPar_5`, `7Networks_RH_SalVentAttn_TempOccPar_6`, `7Networks_RH_SalVentAttn_TempOccPar_7`, `7Networks_RH_SalVentAttn_PrC_1`, `7Networks_RH_SalVentAttn_FrOperIns_1`, `7Networks_RH_SalVentAttn_FrOperIns_2`, `7Networks_RH_SalVentAttn_FrOperIns_3`, `7Networks_RH_SalVentAttn_FrOperIns_4`, `7Networks_RH_SalVentAttn_FrOperIns_5`, `7Networks_RH_SalVentAttn_FrOperIns_6`, `7Networks_RH_SalVentAttn_FrOperIns_7`, `7Networks_RH_SalVentAttn_FrOperIns_8`, `7Networks_RH_SalVentAttn_PFCl_1`, `7Networks_RH_SalVentAttn_Med_1`, `7Networks_RH_SalVentAttn_Med_2`, `7Networks_RH_SalVentAttn_Med_3`, `7Networks_RH_SalVentAttn_Med_4`, `7Networks_RH_SalVentAttn_Med_5`, `7Networks_RH_SalVentAttn_Med_6`, `7Networks_RH_SalVentAttn_Med_7`, `7Networks_RH_SalVentAttn_Med_8`, `7Networks_RH_Limbic_OFC_1`, `7Networks_RH_Limbic_OFC_2`, `7Networks_RH_Limbic_OFC_3`, `7Networks_RH_Limbic_OFC_4`, `7Networks_RH_Limbic_OFC_5`, `7Networks_RH_Limbic_OFC_6`, `7Networks_RH_Limbic_TempPole_1`, `7Networks_RH_Limbic_TempPole_2`, `7Networks_RH_Limbic_TempPole_3`, `7Networks_RH_Limbic_TempPole_4`, `7Networks_RH_Limbic_TempPole_5`, `7Networks_RH_Limbic_TempPole_6`, `7Networks_RH_Limbic_TempPole_7`, `7Networks_RH_Cont_Par_1`, `7Networks_RH_Cont_Par_2`, `7Networks_RH_Cont_Par_3`, `7Networks_RH_Cont_Par_4`, `7Networks_RH_Cont_Par_5`, `7Networks_RH_Cont_Par_6`, `7Networks_RH_Cont_Temp_1`, `7Networks_RH_Cont_Temp_2`, `7Networks_RH_Cont_PFCv_1`, `7Networks_RH_Cont_PFCl_1`, `7Networks_RH_Cont_PFCl_2`, `7Networks_RH_Cont_PFCl_3`, `7Networks_RH_Cont_PFCl_4`, `7Networks_RH_Cont_PFCl_5`, `7Networks_RH_Cont_PFCl_6`, `7Networks_RH_Cont_PFCl_7`, `7Networks_RH_Cont_PFCl_8`, `7Networks_RH_Cont_PFCl_9`, `7Networks_RH_Cont_PFCl_10`, `7Networks_RH_Cont_PFCl_11`, `7Networks_RH_Cont_PFCl_12`, `7Networks_RH_Cont_PFCl_13`, `7Networks_RH_Cont_PFCl_14`, `7Networks_RH_Cont_PFCl_15`, `7Networks_RH_Cont_pCun_1`, `7Networks_RH_Cont_pCun_2`, `7Networks_RH_Cont_Cing_1`, `7Networks_RH_Cont_Cing_2`, `7Networks_RH_Cont_PFCmp_1`, `7Networks_RH_Cont_PFCmp_2`, `7Networks_RH_Default_Par_1`, `7Networks_RH_Default_Par_2`, `7Networks_RH_Default_Par_3`, `7Networks_RH_Default_Par_4`, `7Networks_RH_Default_Par_5`, `7Networks_RH_Default_Temp_1`, `7Networks_RH_Default_Temp_2`, `7Networks_RH_Default_Temp_3`, `7Networks_RH_Default_Temp_4`, `7Networks_RH_Default_Temp_5`, `7Networks_RH_Default_Temp_6`, `7Networks_RH_Default_Temp_7`, `7Networks_RH_Default_Temp_8`, `7Networks_RH_Default_PFCv_1`, `7Networks_RH_Default_PFCv_2`, `7Networks_RH_Default_PFCv_3`, `7Networks_RH_Default_PFCv_4`, `7Networks_RH_Default_PFCdPFCm_1`, `7Networks_RH_Default_PFCdPFCm_2`, `7Networks_RH_Default_PFCdPFCm_3`, `7Networks_RH_Default_PFCdPFCm_4`, `7Networks_RH_Default_PFCdPFCm_5`, `7Networks_RH_Default_PFCdPFCm_6`, `7Networks_RH_Default_PFCdPFCm_7`, `7Networks_RH_Default_PFCdPFCm_8`, `7Networks_RH_Default_PFCdPFCm_9`, `7Networks_RH_Default_PFCdPFCm_10`, `7Networks_RH_Default_PFCdPFCm_11`, `7Networks_RH_Default_PFCdPFCm_12`, `7Networks_RH_Default_PFCdPFCm_13`, `7Networks_RH_Default_pCunPCC_1`, `7Networks_RH_Default_pCunPCC_2`, `7Networks_RH_Default_pCunPCC_3`, `7Networks_RH_Default_pCunPCC_4`, `7Networks_RH_Default_pCunPCC_5`, `7Networks_RH_Default_pCunPCC_6`, `7Networks_RH_Default_pCunPCC_7`, `7Networks_RH_Default_pCunPCC_8`, `7Networks_RH_Default_pCunPCC_9`

??? note "the 1000 region names of `schaefer1000`"

    `7Networks_LH_Vis_1`, `7Networks_LH_Vis_2`, `7Networks_LH_Vis_3`, `7Networks_LH_Vis_4`, `7Networks_LH_Vis_5`, `7Networks_LH_Vis_6`, `7Networks_LH_Vis_7`, `7Networks_LH_Vis_8`, `7Networks_LH_Vis_9`, `7Networks_LH_Vis_10`, `7Networks_LH_Vis_11`, `7Networks_LH_Vis_12`, `7Networks_LH_Vis_13`, `7Networks_LH_Vis_14`, `7Networks_LH_Vis_15`, `7Networks_LH_Vis_16`, `7Networks_LH_Vis_17`, `7Networks_LH_Vis_18`, `7Networks_LH_Vis_19`, `7Networks_LH_Vis_20`, `7Networks_LH_Vis_21`, `7Networks_LH_Vis_22`, `7Networks_LH_Vis_23`, `7Networks_LH_Vis_24`, `7Networks_LH_Vis_25`, `7Networks_LH_Vis_26`, `7Networks_LH_Vis_27`, `7Networks_LH_Vis_28`, `7Networks_LH_Vis_29`, `7Networks_LH_Vis_30`, `7Networks_LH_Vis_31`, `7Networks_LH_Vis_32`, `7Networks_LH_Vis_33`, `7Networks_LH_Vis_34`, `7Networks_LH_Vis_35`, `7Networks_LH_Vis_36`, `7Networks_LH_Vis_37`, `7Networks_LH_Vis_38`, `7Networks_LH_Vis_39`, `7Networks_LH_Vis_40`, `7Networks_LH_Vis_41`, `7Networks_LH_Vis_42`, `7Networks_LH_Vis_43`, `7Networks_LH_Vis_44`, `7Networks_LH_Vis_45`, `7Networks_LH_Vis_46`, `7Networks_LH_Vis_47`, `7Networks_LH_Vis_48`, `7Networks_LH_Vis_49`, `7Networks_LH_Vis_50`, `7Networks_LH_Vis_51`, `7Networks_LH_Vis_52`, `7Networks_LH_Vis_53`, `7Networks_LH_Vis_54`, `7Networks_LH_Vis_55`, `7Networks_LH_Vis_56`, `7Networks_LH_Vis_57`, `7Networks_LH_Vis_58`, `7Networks_LH_Vis_59`, `7Networks_LH_Vis_60`, `7Networks_LH_Vis_61`, `7Networks_LH_Vis_62`, `7Networks_LH_Vis_63`, `7Networks_LH_Vis_64`, `7Networks_LH_Vis_65`, `7Networks_LH_Vis_66`, `7Networks_LH_Vis_67`, `7Networks_LH_Vis_68`, `7Networks_LH_Vis_69`, `7Networks_LH_Vis_70`, `7Networks_LH_Vis_71`, `7Networks_LH_Vis_72`, `7Networks_LH_Vis_73`, `7Networks_LH_Vis_74`, `7Networks_LH_Vis_75`, `7Networks_LH_Vis_76`, `7Networks_LH_Vis_77`, `7Networks_LH_Vis_78`, `7Networks_LH_Vis_79`, `7Networks_LH_Vis_80`, `7Networks_LH_Vis_81`, `7Networks_LH_SomMot_1`, `7Networks_LH_SomMot_2`, `7Networks_LH_SomMot_3`, `7Networks_LH_SomMot_4`, `7Networks_LH_SomMot_5`, `7Networks_LH_SomMot_6`, `7Networks_LH_SomMot_7`, `7Networks_LH_SomMot_8`, `7Networks_LH_SomMot_9`, `7Networks_LH_SomMot_10`, `7Networks_LH_SomMot_11`, `7Networks_LH_SomMot_12`, `7Networks_LH_SomMot_13`, `7Networks_LH_SomMot_14`, `7Networks_LH_SomMot_15`, `7Networks_LH_SomMot_16`, `7Networks_LH_SomMot_17`, `7Networks_LH_SomMot_18`, `7Networks_LH_SomMot_19`, `7Networks_LH_SomMot_20`, `7Networks_LH_SomMot_21`, `7Networks_LH_SomMot_22`, `7Networks_LH_SomMot_23`, `7Networks_LH_SomMot_24`, `7Networks_LH_SomMot_25`, `7Networks_LH_SomMot_26`, `7Networks_LH_SomMot_27`, `7Networks_LH_SomMot_28`, `7Networks_LH_SomMot_29`, `7Networks_LH_SomMot_30`, `7Networks_LH_SomMot_31`, `7Networks_LH_SomMot_32`, `7Networks_LH_SomMot_33`, `7Networks_LH_SomMot_34`, `7Networks_LH_SomMot_35`, `7Networks_LH_SomMot_36`, `7Networks_LH_SomMot_37`, `7Networks_LH_SomMot_38`, `7Networks_LH_SomMot_39`, `7Networks_LH_SomMot_40`, `7Networks_LH_SomMot_41`, `7Networks_LH_SomMot_42`, `7Networks_LH_SomMot_43`, `7Networks_LH_SomMot_44`, `7Networks_LH_SomMot_45`, `7Networks_LH_SomMot_46`, `7Networks_LH_SomMot_47`, `7Networks_LH_SomMot_48`, `7Networks_LH_SomMot_49`, `7Networks_LH_SomMot_50`, `7Networks_LH_SomMot_51`, `7Networks_LH_SomMot_52`, `7Networks_LH_SomMot_53`, `7Networks_LH_SomMot_54`, `7Networks_LH_SomMot_55`, `7Networks_LH_SomMot_56`, `7Networks_LH_SomMot_57`, `7Networks_LH_SomMot_58`, `7Networks_LH_SomMot_59`, `7Networks_LH_SomMot_60`, `7Networks_LH_SomMot_61`, `7Networks_LH_SomMot_62`, `7Networks_LH_SomMot_63`, `7Networks_LH_SomMot_64`, `7Networks_LH_SomMot_65`, `7Networks_LH_SomMot_66`, `7Networks_LH_SomMot_67`, `7Networks_LH_SomMot_68`, `7Networks_LH_SomMot_69`, `7Networks_LH_SomMot_70`, `7Networks_LH_SomMot_71`, `7Networks_LH_SomMot_72`, `7Networks_LH_SomMot_73`, `7Networks_LH_SomMot_74`, `7Networks_LH_SomMot_75`, `7Networks_LH_SomMot_76`, `7Networks_LH_SomMot_77`, `7Networks_LH_SomMot_78`, `7Networks_LH_SomMot_79`, `7Networks_LH_SomMot_80`, `7Networks_LH_SomMot_81`, `7Networks_LH_SomMot_82`, `7Networks_LH_SomMot_83`, `7Networks_LH_SomMot_84`, `7Networks_LH_SomMot_85`, `7Networks_LH_SomMot_86`, `7Networks_LH_SomMot_87`, `7Networks_LH_SomMot_88`, `7Networks_LH_SomMot_89`, `7Networks_LH_SomMot_90`, `7Networks_LH_SomMot_91`, `7Networks_LH_DorsAttn_Post_1`, `7Networks_LH_DorsAttn_Post_2`, `7Networks_LH_DorsAttn_Post_3`, `7Networks_LH_DorsAttn_Post_4`, `7Networks_LH_DorsAttn_Post_5`, `7Networks_LH_DorsAttn_Post_6`, `7Networks_LH_DorsAttn_Post_7`, `7Networks_LH_DorsAttn_Post_8`, `7Networks_LH_DorsAttn_Post_9`, `7Networks_LH_DorsAttn_Post_10`, `7Networks_LH_DorsAttn_Post_11`, `7Networks_LH_DorsAttn_Post_12`, `7Networks_LH_DorsAttn_Post_13`, `7Networks_LH_DorsAttn_Post_14`, `7Networks_LH_DorsAttn_Post_15`, `7Networks_LH_DorsAttn_Post_16`, `7Networks_LH_DorsAttn_Post_17`, `7Networks_LH_DorsAttn_Post_18`, `7Networks_LH_DorsAttn_Post_19`, `7Networks_LH_DorsAttn_Post_20`, `7Networks_LH_DorsAttn_Post_21`, `7Networks_LH_DorsAttn_Post_22`, `7Networks_LH_DorsAttn_Post_23`, `7Networks_LH_DorsAttn_Post_24`, `7Networks_LH_DorsAttn_Post_25`, `7Networks_LH_DorsAttn_Post_26`, `7Networks_LH_DorsAttn_Post_27`, `7Networks_LH_DorsAttn_Post_28`, `7Networks_LH_DorsAttn_Post_29`, `7Networks_LH_DorsAttn_Post_30`, `7Networks_LH_DorsAttn_Post_31`, `7Networks_LH_DorsAttn_Post_32`, `7Networks_LH_DorsAttn_Post_33`, `7Networks_LH_DorsAttn_Post_34`, `7Networks_LH_DorsAttn_Post_35`, `7Networks_LH_DorsAttn_Post_36`, `7Networks_LH_DorsAttn_Post_37`, `7Networks_LH_DorsAttn_Post_38`, `7Networks_LH_DorsAttn_Post_39`, `7Networks_LH_DorsAttn_Post_40`, `7Networks_LH_DorsAttn_Post_41`, `7Networks_LH_DorsAttn_Post_42`, `7Networks_LH_DorsAttn_Post_43`, `7Networks_LH_DorsAttn_Post_44`, `7Networks_LH_DorsAttn_Post_45`, `7Networks_LH_DorsAttn_Post_46`, `7Networks_LH_DorsAttn_Post_47`, `7Networks_LH_DorsAttn_Post_48`, `7Networks_LH_DorsAttn_Post_49`, `7Networks_LH_DorsAttn_Post_50`, `7Networks_LH_DorsAttn_FEF_1`, `7Networks_LH_DorsAttn_FEF_2`, `7Networks_LH_DorsAttn_FEF_3`, `7Networks_LH_DorsAttn_FEF_4`, `7Networks_LH_DorsAttn_FEF_5`, `7Networks_LH_DorsAttn_FEF_6`, `7Networks_LH_DorsAttn_FEF_7`, `7Networks_LH_DorsAttn_PrCv_1`, `7Networks_LH_DorsAttn_PrCv_2`, `7Networks_LH_DorsAttn_PrCv_3`, `7Networks_LH_DorsAttn_PrCv_4`, `7Networks_LH_SalVentAttn_ParOper_1`, `7Networks_LH_SalVentAttn_ParOper_2`, `7Networks_LH_SalVentAttn_ParOper_3`, `7Networks_LH_SalVentAttn_ParOper_4`, `7Networks_LH_SalVentAttn_ParOper_5`, `7Networks_LH_SalVentAttn_ParOper_6`, `7Networks_LH_SalVentAttn_ParOper_7`, `7Networks_LH_SalVentAttn_ParOper_8`, `7Networks_LH_SalVentAttn_ParOper_9`, `7Networks_LH_SalVentAttn_TempOcc_1`, `7Networks_LH_SalVentAttn_TempOcc_2`, `7Networks_LH_SalVentAttn_FrOperIns_1`, `7Networks_LH_SalVentAttn_FrOperIns_2`, `7Networks_LH_SalVentAttn_FrOperIns_3`, `7Networks_LH_SalVentAttn_FrOperIns_4`, `7Networks_LH_SalVentAttn_FrOperIns_5`, `7Networks_LH_SalVentAttn_FrOperIns_6`, `7Networks_LH_SalVentAttn_FrOperIns_7`, `7Networks_LH_SalVentAttn_FrOperIns_8`, `7Networks_LH_SalVentAttn_FrOperIns_9`, `7Networks_LH_SalVentAttn_FrOperIns_10`, `7Networks_LH_SalVentAttn_FrOperIns_11`, `7Networks_LH_SalVentAttn_FrOperIns_12`, `7Networks_LH_SalVentAttn_FrOperIns_13`, `7Networks_LH_SalVentAttn_FrOperIns_14`, `7Networks_LH_SalVentAttn_FrOperIns_15`, `7Networks_LH_SalVentAttn_FrOperIns_16`, `7Networks_LH_SalVentAttn_FrOperIns_17`, `7Networks_LH_SalVentAttn_FrOperIns_18`, `7Networks_LH_SalVentAttn_FrOperIns_19`, `7Networks_LH_SalVentAttn_FrOperIns_20`, `7Networks_LH_SalVentAttn_FrOperIns_21`, `7Networks_LH_SalVentAttn_FrOperIns_22`, `7Networks_LH_SalVentAttn_FrOperIns_23`, `7Networks_LH_SalVentAttn_PFCl_1`, `7Networks_LH_SalVentAttn_PFCl_2`, `7Networks_LH_SalVentAttn_Med_1`, `7Networks_LH_SalVentAttn_Med_2`, `7Networks_LH_SalVentAttn_Med_3`, `7Networks_LH_SalVentAttn_Med_4`, `7Networks_LH_SalVentAttn_Med_5`, `7Networks_LH_SalVentAttn_Med_6`, `7Networks_LH_SalVentAttn_Med_7`, `7Networks_LH_SalVentAttn_Med_8`, `7Networks_LH_SalVentAttn_Med_9`, `7Networks_LH_SalVentAttn_Med_10`, `7Networks_LH_SalVentAttn_Med_11`, `7Networks_LH_SalVentAttn_Med_12`, `7Networks_LH_SalVentAttn_Med_13`, `7Networks_LH_SalVentAttn_Med_14`, `7Networks_LH_SalVentAttn_Med_15`, `7Networks_LH_SalVentAttn_Med_16`, `7Networks_LH_SalVentAttn_Med_17`, `7Networks_LH_SalVentAttn_Med_18`, `7Networks_LH_SalVentAttn_Med_19`, `7Networks_LH_Limbic_OFC_1`, `7Networks_LH_Limbic_OFC_2`, `7Networks_LH_Limbic_OFC_3`, `7Networks_LH_Limbic_OFC_4`, `7Networks_LH_Limbic_OFC_5`, `7Networks_LH_Limbic_OFC_6`, `7Networks_LH_Limbic_OFC_7`, `7Networks_LH_Limbic_OFC_8`, `7Networks_LH_Limbic_OFC_9`, `7Networks_LH_Limbic_OFC_10`, `7Networks_LH_Limbic_OFC_11`, `7Networks_LH_Limbic_OFC_12`, `7Networks_LH_Limbic_OFC_13`, `7Networks_LH_Limbic_OFC_14`, `7Networks_LH_Limbic_TempPole_1`, `7Networks_LH_Limbic_TempPole_2`, `7Networks_LH_Limbic_TempPole_3`, `7Networks_LH_Limbic_TempPole_4`, `7Networks_LH_Limbic_TempPole_5`, `7Networks_LH_Limbic_TempPole_6`, `7Networks_LH_Limbic_TempPole_7`, `7Networks_LH_Limbic_TempPole_8`, `7Networks_LH_Limbic_TempPole_9`, `7Networks_LH_Limbic_TempPole_10`, `7Networks_LH_Limbic_TempPole_11`, `7Networks_LH_Limbic_TempPole_12`, `7Networks_LH_Limbic_TempPole_13`, `7Networks_LH_Limbic_TempPole_14`, `7Networks_LH_Limbic_TempPole_15`, `7Networks_LH_Cont_Par_1`, `7Networks_LH_Cont_Par_2`, `7Networks_LH_Cont_Par_3`, `7Networks_LH_Cont_Par_4`, `7Networks_LH_Cont_Par_5`, `7Networks_LH_Cont_Par_6`, `7Networks_LH_Cont_Par_7`, `7Networks_LH_Cont_Par_8`, `7Networks_LH_Cont_Par_9`, `7Networks_LH_Cont_Par_10`, `7Networks_LH_Cont_Par_11`, `7Networks_LH_Cont_Par_12`, `7Networks_LH_Cont_Par_13`, `7Networks_LH_Cont_Par_14`, `7Networks_LH_Cont_Par_15`, `7Networks_LH_Cont_Temp_1`, `7Networks_LH_Cont_Temp_2`, `7Networks_LH_Cont_Temp_3`, `7Networks_LH_Cont_Temp_4`, `7Networks_LH_Cont_PFCd_1`, `7Networks_LH_Cont_PFCl_1`, `7Networks_LH_Cont_PFCl_2`, `7Networks_LH_Cont_PFCl_3`, `7Networks_LH_Cont_PFCl_4`, `7Networks_LH_Cont_PFCl_5`, `7Networks_LH_Cont_PFCl_6`, `7Networks_LH_Cont_PFCl_7`, `7Networks_LH_Cont_PFCl_8`, `7Networks_LH_Cont_PFCl_9`, `7Networks_LH_Cont_PFCl_10`, `7Networks_LH_Cont_PFCl_11`, `7Networks_LH_Cont_PFCl_12`, `7Networks_LH_Cont_PFCl_13`, `7Networks_LH_Cont_PFCl_14`, `7Networks_LH_Cont_PFCl_15`, `7Networks_LH_Cont_PFCl_16`, `7Networks_LH_Cont_PFCl_17`, `7Networks_LH_Cont_PFCl_18`, `7Networks_LH_Cont_PFCl_19`, `7Networks_LH_Cont_PFCl_20`, `7Networks_LH_Cont_OFC_1`, `7Networks_LH_Cont_PFCv_1`, `7Networks_LH_Cont_PFCv_2`, `7Networks_LH_Cont_pCun_1`, `7Networks_LH_Cont_pCun_2`, `7Networks_LH_Cont_pCun_3`, `7Networks_LH_Cont_pCun_4`, `7Networks_LH_Cont_Cing_1`, `7Networks_LH_Cont_Cing_2`, `7Networks_LH_Cont_Cing_3`, `7Networks_LH_Cont_Cing_4`, `7Networks_LH_Cont_Cing_5`, `7Networks_LH_Cont_Cing_6`, `7Networks_LH_Cont_Cing_7`, `7Networks_LH_Cont_Cing_8`, `7Networks_LH_Cont_PFCmp_1`, `7Networks_LH_Cont_PFCmp_2`, `7Networks_LH_Default_Par_1`, `7Networks_LH_Default_Par_2`, `7Networks_LH_Default_Par_3`, `7Networks_LH_Default_Par_4`, `7Networks_LH_Default_Par_5`, `7Networks_LH_Default_Par_6`, `7Networks_LH_Default_Par_7`, `7Networks_LH_Default_Par_8`, `7Networks_LH_Default_Par_9`, `7Networks_LH_Default_Par_10`, `7Networks_LH_Default_Par_11`, `7Networks_LH_Default_Par_12`, `7Networks_LH_Default_Par_13`, `7Networks_LH_Default_Par_14`, `7Networks_LH_Default_Par_15`, `7Networks_LH_Default_Par_16`, `7Networks_LH_Default_Par_17`, `7Networks_LH_Default_Par_18`, `7Networks_LH_Default_Par_19`, `7Networks_LH_Default_Temp_1`, `7Networks_LH_Default_Temp_2`, `7Networks_LH_Default_Temp_3`, `7Networks_LH_Default_Temp_4`, `7Networks_LH_Default_Temp_5`, `7Networks_LH_Default_Temp_6`, `7Networks_LH_Default_Temp_7`, `7Networks_LH_Default_Temp_8`, `7Networks_LH_Default_Temp_9`, `7Networks_LH_Default_Temp_10`, `7Networks_LH_Default_Temp_11`, `7Networks_LH_Default_Temp_12`, `7Networks_LH_Default_Temp_13`, `7Networks_LH_Default_Temp_14`, `7Networks_LH_Default_Temp_15`, `7Networks_LH_Default_Temp_16`, `7Networks_LH_Default_Temp_17`, `7Networks_LH_Default_Temp_18`, `7Networks_LH_Default_Temp_19`, `7Networks_LH_Default_Temp_20`, `7Networks_LH_Default_Temp_21`, `7Networks_LH_Default_Temp_22`, `7Networks_LH_Default_PFC_1`, `7Networks_LH_Default_PFC_2`, `7Networks_LH_Default_PFC_3`, `7Networks_LH_Default_PFC_4`, `7Networks_LH_Default_PFC_5`, `7Networks_LH_Default_PFC_6`, `7Networks_LH_Default_PFC_7`, `7Networks_LH_Default_PFC_8`, `7Networks_LH_Default_PFC_9`, `7Networks_LH_Default_PFC_10`, `7Networks_LH_Default_PFC_11`, `7Networks_LH_Default_PFC_12`, `7Networks_LH_Default_PFC_13`, `7Networks_LH_Default_PFC_14`, `7Networks_LH_Default_PFC_15`, `7Networks_LH_Default_PFC_16`, `7Networks_LH_Default_PFC_17`, `7Networks_LH_Default_PFC_18`, `7Networks_LH_Default_PFC_19`, `7Networks_LH_Default_PFC_20`, `7Networks_LH_Default_PFC_21`, `7Networks_LH_Default_PFC_22`, `7Networks_LH_Default_PFC_23`, `7Networks_LH_Default_PFC_24`, `7Networks_LH_Default_PFC_25`, `7Networks_LH_Default_PFC_26`, `7Networks_LH_Default_PFC_27`, `7Networks_LH_Default_PFC_28`, `7Networks_LH_Default_PFC_29`, `7Networks_LH_Default_PFC_30`, `7Networks_LH_Default_PFC_31`, `7Networks_LH_Default_PFC_32`, `7Networks_LH_Default_PFC_33`, `7Networks_LH_Default_PFC_34`, `7Networks_LH_Default_PFC_35`, `7Networks_LH_Default_PFC_36`, `7Networks_LH_Default_PFC_37`, `7Networks_LH_Default_PFC_38`, `7Networks_LH_Default_PFC_39`, `7Networks_LH_Default_PFC_40`, `7Networks_LH_Default_PFC_41`, `7Networks_LH_Default_PFC_42`, `7Networks_LH_Default_PFC_43`, `7Networks_LH_Default_PFC_44`, `7Networks_LH_Default_PFC_45`, `7Networks_LH_Default_PFC_46`, `7Networks_LH_Default_PFC_47`, `7Networks_LH_Default_PFC_48`, `7Networks_LH_Default_PFC_49`, `7Networks_LH_Default_PFC_50`, `7Networks_LH_Default_pCunPCC_1`, `7Networks_LH_Default_pCunPCC_2`, `7Networks_LH_Default_pCunPCC_3`, `7Networks_LH_Default_pCunPCC_4`, `7Networks_LH_Default_pCunPCC_5`, `7Networks_LH_Default_pCunPCC_6`, `7Networks_LH_Default_pCunPCC_7`, `7Networks_LH_Default_pCunPCC_8`, `7Networks_LH_Default_pCunPCC_9`, `7Networks_LH_Default_pCunPCC_10`, `7Networks_LH_Default_pCunPCC_11`, `7Networks_LH_Default_pCunPCC_12`, `7Networks_LH_Default_pCunPCC_13`, `7Networks_LH_Default_pCunPCC_14`, `7Networks_LH_Default_pCunPCC_15`, `7Networks_LH_Default_pCunPCC_16`, `7Networks_LH_Default_pCunPCC_17`, `7Networks_LH_Default_pCunPCC_18`, `7Networks_LH_Default_pCunPCC_19`, `7Networks_LH_Default_pCunPCC_20`, `7Networks_LH_Default_pCunPCC_21`, `7Networks_LH_Default_pCunPCC_22`, `7Networks_LH_Default_pCunPCC_23`, `7Networks_LH_Default_pCunPCC_24`, `7Networks_LH_Default_pCunPCC_25`, `7Networks_LH_Default_pCunPCC_26`, `7Networks_LH_Default_pCunPCC_27`, `7Networks_LH_Default_pCunPCC_28`, `7Networks_LH_Default_pCunPCC_29`, `7Networks_LH_Default_pCunPCC_30`, `7Networks_LH_Default_pCunPCC_31`, `7Networks_LH_Default_pCunPCC_32`, `7Networks_LH_Default_PHC_1`, `7Networks_LH_Default_PHC_2`, `7Networks_LH_Default_PHC_3`, `7Networks_RH_Vis_1`, `7Networks_RH_Vis_2`, `7Networks_RH_Vis_3`, `7Networks_RH_Vis_4`, `7Networks_RH_Vis_5`, `7Networks_RH_Vis_6`, `7Networks_RH_Vis_7`, `7Networks_RH_Vis_8`, `7Networks_RH_Vis_9`, `7Networks_RH_Vis_10`, `7Networks_RH_Vis_11`, `7Networks_RH_Vis_12`, `7Networks_RH_Vis_13`, `7Networks_RH_Vis_14`, `7Networks_RH_Vis_15`, `7Networks_RH_Vis_16`, `7Networks_RH_Vis_17`, `7Networks_RH_Vis_18`, `7Networks_RH_Vis_19`, `7Networks_RH_Vis_20`, `7Networks_RH_Vis_21`, `7Networks_RH_Vis_22`, `7Networks_RH_Vis_23`, `7Networks_RH_Vis_24`, `7Networks_RH_Vis_25`, `7Networks_RH_Vis_26`, `7Networks_RH_Vis_27`, `7Networks_RH_Vis_28`, `7Networks_RH_Vis_29`, `7Networks_RH_Vis_30`, `7Networks_RH_Vis_31`, `7Networks_RH_Vis_32`, `7Networks_RH_Vis_33`, `7Networks_RH_Vis_34`, `7Networks_RH_Vis_35`, `7Networks_RH_Vis_36`, `7Networks_RH_Vis_37`, `7Networks_RH_Vis_38`, `7Networks_RH_Vis_39`, `7Networks_RH_Vis_40`, `7Networks_RH_Vis_41`, `7Networks_RH_Vis_42`, `7Networks_RH_Vis_43`, `7Networks_RH_Vis_44`, `7Networks_RH_Vis_45`, `7Networks_RH_Vis_46`, `7Networks_RH_Vis_47`, `7Networks_RH_Vis_48`, `7Networks_RH_Vis_49`, `7Networks_RH_Vis_50`, `7Networks_RH_Vis_51`, `7Networks_RH_Vis_52`, `7Networks_RH_Vis_53`, `7Networks_RH_Vis_54`, `7Networks_RH_Vis_55`, `7Networks_RH_Vis_56`, `7Networks_RH_Vis_57`, `7Networks_RH_Vis_58`, `7Networks_RH_Vis_59`, `7Networks_RH_Vis_60`, `7Networks_RH_Vis_61`, `7Networks_RH_Vis_62`, `7Networks_RH_Vis_63`, `7Networks_RH_Vis_64`, `7Networks_RH_Vis_65`, `7Networks_RH_Vis_66`, `7Networks_RH_Vis_67`, `7Networks_RH_Vis_68`, `7Networks_RH_Vis_69`, `7Networks_RH_Vis_70`, `7Networks_RH_Vis_71`, `7Networks_RH_Vis_72`, `7Networks_RH_Vis_73`, `7Networks_RH_Vis_74`, `7Networks_RH_Vis_75`, `7Networks_RH_Vis_76`, `7Networks_RH_Vis_77`, `7Networks_RH_Vis_78`, `7Networks_RH_Vis_79`, `7Networks_RH_Vis_80`, `7Networks_RH_Vis_81`, `7Networks_RH_SomMot_1`, `7Networks_RH_SomMot_2`, `7Networks_RH_SomMot_3`, `7Networks_RH_SomMot_4`, `7Networks_RH_SomMot_5`, `7Networks_RH_SomMot_6`, `7Networks_RH_SomMot_7`, `7Networks_RH_SomMot_8`, `7Networks_RH_SomMot_9`, `7Networks_RH_SomMot_10`, `7Networks_RH_SomMot_11`, `7Networks_RH_SomMot_12`, `7Networks_RH_SomMot_13`, `7Networks_RH_SomMot_14`, `7Networks_RH_SomMot_15`, `7Networks_RH_SomMot_16`, `7Networks_RH_SomMot_17`, `7Networks_RH_SomMot_18`, `7Networks_RH_SomMot_19`, `7Networks_RH_SomMot_20`, `7Networks_RH_SomMot_21`, `7Networks_RH_SomMot_22`, `7Networks_RH_SomMot_23`, `7Networks_RH_SomMot_24`, `7Networks_RH_SomMot_25`, `7Networks_RH_SomMot_26`, `7Networks_RH_SomMot_27`, `7Networks_RH_SomMot_28`, `7Networks_RH_SomMot_29`, `7Networks_RH_SomMot_30`, `7Networks_RH_SomMot_31`, `7Networks_RH_SomMot_32`, `7Networks_RH_SomMot_33`, `7Networks_RH_SomMot_34`, `7Networks_RH_SomMot_35`, `7Networks_RH_SomMot_36`, `7Networks_RH_SomMot_37`, `7Networks_RH_SomMot_38`, `7Networks_RH_SomMot_39`, `7Networks_RH_SomMot_40`, `7Networks_RH_SomMot_41`, `7Networks_RH_SomMot_42`, `7Networks_RH_SomMot_43`, `7Networks_RH_SomMot_44`, `7Networks_RH_SomMot_45`, `7Networks_RH_SomMot_46`, `7Networks_RH_SomMot_47`, `7Networks_RH_SomMot_48`, `7Networks_RH_SomMot_49`, `7Networks_RH_SomMot_50`, `7Networks_RH_SomMot_51`, `7Networks_RH_SomMot_52`, `7Networks_RH_SomMot_53`, `7Networks_RH_SomMot_54`, `7Networks_RH_SomMot_55`, `7Networks_RH_SomMot_56`, `7Networks_RH_SomMot_57`, `7Networks_RH_SomMot_58`, `7Networks_RH_SomMot_59`, `7Networks_RH_SomMot_60`, `7Networks_RH_SomMot_61`, `7Networks_RH_SomMot_62`, `7Networks_RH_SomMot_63`, `7Networks_RH_SomMot_64`, `7Networks_RH_SomMot_65`, `7Networks_RH_SomMot_66`, `7Networks_RH_SomMot_67`, `7Networks_RH_SomMot_68`, `7Networks_RH_SomMot_69`, `7Networks_RH_SomMot_70`, `7Networks_RH_SomMot_71`, `7Networks_RH_SomMot_72`, `7Networks_RH_SomMot_73`, `7Networks_RH_SomMot_74`, `7Networks_RH_SomMot_75`, `7Networks_RH_SomMot_76`, `7Networks_RH_SomMot_77`, `7Networks_RH_SomMot_78`, `7Networks_RH_SomMot_79`, `7Networks_RH_SomMot_80`, `7Networks_RH_SomMot_81`, `7Networks_RH_SomMot_82`, `7Networks_RH_SomMot_83`, `7Networks_RH_SomMot_84`, `7Networks_RH_SomMot_85`, `7Networks_RH_SomMot_86`, `7Networks_RH_SomMot_87`, `7Networks_RH_SomMot_88`, `7Networks_RH_SomMot_89`, `7Networks_RH_SomMot_90`, `7Networks_RH_SomMot_91`, `7Networks_RH_SomMot_92`, `7Networks_RH_SomMot_93`, `7Networks_RH_SomMot_94`, `7Networks_RH_SomMot_95`, `7Networks_RH_SomMot_96`, `7Networks_RH_SomMot_97`, `7Networks_RH_SomMot_98`, `7Networks_RH_SomMot_99`, `7Networks_RH_SomMot_100`, `7Networks_RH_SomMot_101`, `7Networks_RH_SomMot_102`, `7Networks_RH_SomMot_103`, `7Networks_RH_DorsAttn_Post_1`, `7Networks_RH_DorsAttn_Post_2`, `7Networks_RH_DorsAttn_Post_3`, `7Networks_RH_DorsAttn_Post_4`, `7Networks_RH_DorsAttn_Post_5`, `7Networks_RH_DorsAttn_Post_6`, `7Networks_RH_DorsAttn_Post_7`, `7Networks_RH_DorsAttn_Post_8`, `7Networks_RH_DorsAttn_Post_9`, `7Networks_RH_DorsAttn_Post_10`, `7Networks_RH_DorsAttn_Post_11`, `7Networks_RH_DorsAttn_Post_12`, `7Networks_RH_DorsAttn_Post_13`, `7Networks_RH_DorsAttn_Post_14`, `7Networks_RH_DorsAttn_Post_15`, `7Networks_RH_DorsAttn_Post_16`, `7Networks_RH_DorsAttn_Post_17`, `7Networks_RH_DorsAttn_Post_18`, `7Networks_RH_DorsAttn_Post_19`, `7Networks_RH_DorsAttn_Post_20`, `7Networks_RH_DorsAttn_Post_21`, `7Networks_RH_DorsAttn_Post_22`, `7Networks_RH_DorsAttn_Post_23`, `7Networks_RH_DorsAttn_Post_24`, `7Networks_RH_DorsAttn_Post_25`, `7Networks_RH_DorsAttn_Post_26`, `7Networks_RH_DorsAttn_Post_27`, `7Networks_RH_DorsAttn_Post_28`, `7Networks_RH_DorsAttn_Post_29`, `7Networks_RH_DorsAttn_Post_30`, `7Networks_RH_DorsAttn_Post_31`, `7Networks_RH_DorsAttn_Post_32`, `7Networks_RH_DorsAttn_Post_33`, `7Networks_RH_DorsAttn_Post_34`, `7Networks_RH_DorsAttn_Post_35`, `7Networks_RH_DorsAttn_Post_36`, `7Networks_RH_DorsAttn_Post_37`, `7Networks_RH_DorsAttn_Post_38`, `7Networks_RH_DorsAttn_Post_39`, `7Networks_RH_DorsAttn_Post_40`, `7Networks_RH_DorsAttn_Post_41`, `7Networks_RH_DorsAttn_Post_42`, `7Networks_RH_DorsAttn_Post_43`, `7Networks_RH_DorsAttn_Post_44`, `7Networks_RH_DorsAttn_Post_45`, `7Networks_RH_DorsAttn_Post_46`, `7Networks_RH_DorsAttn_Post_47`, `7Networks_RH_DorsAttn_Post_48`, `7Networks_RH_DorsAttn_Post_49`, `7Networks_RH_DorsAttn_Post_50`, `7Networks_RH_DorsAttn_Post_51`, `7Networks_RH_DorsAttn_Post_52`, `7Networks_RH_DorsAttn_FEF_1`, `7Networks_RH_DorsAttn_FEF_2`, `7Networks_RH_DorsAttn_FEF_3`, `7Networks_RH_DorsAttn_FEF_4`, `7Networks_RH_DorsAttn_FEF_5`, `7Networks_RH_DorsAttn_FEF_6`, `7Networks_RH_DorsAttn_PrCv_1`, `7Networks_RH_DorsAttn_PrCv_2`, `7Networks_RH_DorsAttn_PrCv_3`, `7Networks_RH_SalVentAttn_TempOccPar_1`, `7Networks_RH_SalVentAttn_TempOccPar_2`, `7Networks_RH_SalVentAttn_TempOccPar_3`, `7Networks_RH_SalVentAttn_TempOccPar_4`, `7Networks_RH_SalVentAttn_TempOccPar_5`, `7Networks_RH_SalVentAttn_TempOccPar_6`, `7Networks_RH_SalVentAttn_TempOccPar_7`, `7Networks_RH_SalVentAttn_TempOccPar_8`, `7Networks_RH_SalVentAttn_TempOccPar_9`, `7Networks_RH_SalVentAttn_TempOccPar_10`, `7Networks_RH_SalVentAttn_TempOccPar_11`, `7Networks_RH_SalVentAttn_TempOccPar_12`, `7Networks_RH_SalVentAttn_TempOccPar_13`, `7Networks_RH_SalVentAttn_TempOccPar_14`, `7Networks_RH_SalVentAttn_TempOccPar_15`, `7Networks_RH_SalVentAttn_TempOccPar_16`, `7Networks_RH_SalVentAttn_TempOccPar_17`, `7Networks_RH_SalVentAttn_TempOccPar_18`, `7Networks_RH_SalVentAttn_PrC_1`, `7Networks_RH_SalVentAttn_PrC_2`, `7Networks_RH_SalVentAttn_FrOperIns_1`, `7Networks_RH_SalVentAttn_FrOperIns_2`, `7Networks_RH_SalVentAttn_FrOperIns_3`, `7Networks_RH_SalVentAttn_FrOperIns_4`, `7Networks_RH_SalVentAttn_FrOperIns_5`, `7Networks_RH_SalVentAttn_FrOperIns_6`, `7Networks_RH_SalVentAttn_FrOperIns_7`, `7Networks_RH_SalVentAttn_FrOperIns_8`, `7Networks_RH_SalVentAttn_FrOperIns_9`, `7Networks_RH_SalVentAttn_FrOperIns_10`, `7Networks_RH_SalVentAttn_FrOperIns_11`, `7Networks_RH_SalVentAttn_FrOperIns_12`, `7Networks_RH_SalVentAttn_FrOperIns_13`, `7Networks_RH_SalVentAttn_FrOperIns_14`, `7Networks_RH_SalVentAttn_FrOperIns_15`, `7Networks_RH_SalVentAttn_FrOperIns_16`, `7Networks_RH_SalVentAttn_FrOperIns_17`, `7Networks_RH_SalVentAttn_FrOperIns_18`, `7Networks_RH_SalVentAttn_FrOperIns_19`, `7Networks_RH_SalVentAttn_FrOperIns_20`, `7Networks_RH_SalVentAttn_FrOperIns_21`, `7Networks_RH_SalVentAttn_FrOperIns_22`, `7Networks_RH_SalVentAttn_FrOperIns_23`, `7Networks_RH_SalVentAttn_FrOperIns_24`, `7Networks_RH_SalVentAttn_PFCl_1`, `7Networks_RH_SalVentAttn_PFCl_2`, `7Networks_RH_SalVentAttn_Med_1`, `7Networks_RH_SalVentAttn_Med_2`, `7Networks_RH_SalVentAttn_Med_3`, `7Networks_RH_SalVentAttn_Med_4`, `7Networks_RH_SalVentAttn_Med_5`, `7Networks_RH_SalVentAttn_Med_6`, `7Networks_RH_SalVentAttn_Med_7`, `7Networks_RH_SalVentAttn_Med_8`, `7Networks_RH_SalVentAttn_Med_9`, `7Networks_RH_SalVentAttn_Med_10`, `7Networks_RH_SalVentAttn_Med_11`, `7Networks_RH_SalVentAttn_Med_12`, `7Networks_RH_SalVentAttn_Med_13`, `7Networks_RH_SalVentAttn_Med_14`, `7Networks_RH_SalVentAttn_Med_15`, `7Networks_RH_SalVentAttn_Med_16`, `7Networks_RH_SalVentAttn_Med_17`, `7Networks_RH_SalVentAttn_Med_18`, `7Networks_RH_SalVentAttn_Med_19`, `7Networks_RH_SalVentAttn_Med_20`, `7Networks_RH_Limbic_OFC_1`, `7Networks_RH_Limbic_OFC_2`, `7Networks_RH_Limbic_OFC_3`, `7Networks_RH_Limbic_OFC_4`, `7Networks_RH_Limbic_OFC_5`, `7Networks_RH_Limbic_OFC_6`, `7Networks_RH_Limbic_OFC_7`, `7Networks_RH_Limbic_OFC_8`, `7Networks_RH_Limbic_OFC_9`, `7Networks_RH_Limbic_OFC_10`, `7Networks_RH_Limbic_OFC_11`, `7Networks_RH_Limbic_OFC_12`, `7Networks_RH_Limbic_OFC_13`, `7Networks_RH_Limbic_OFC_14`, `7Networks_RH_Limbic_TempPole_1`, `7Networks_RH_Limbic_TempPole_2`, `7Networks_RH_Limbic_TempPole_3`, `7Networks_RH_Limbic_TempPole_4`, `7Networks_RH_Limbic_TempPole_5`, `7Networks_RH_Limbic_TempPole_6`, `7Networks_RH_Limbic_TempPole_7`, `7Networks_RH_Limbic_TempPole_8`, `7Networks_RH_Limbic_TempPole_9`, `7Networks_RH_Limbic_TempPole_10`, `7Networks_RH_Limbic_TempPole_11`, `7Networks_RH_Limbic_TempPole_12`, `7Networks_RH_Limbic_TempPole_13`, `7Networks_RH_Limbic_TempPole_14`, `7Networks_RH_Limbic_TempPole_15`, `7Networks_RH_Limbic_TempPole_16`, `7Networks_RH_Limbic_TempPole_17`, `7Networks_RH_Cont_Par_1`, `7Networks_RH_Cont_Par_2`, `7Networks_RH_Cont_Par_3`, `7Networks_RH_Cont_Par_4`, `7Networks_RH_Cont_Par_5`, `7Networks_RH_Cont_Par_6`, `7Networks_RH_Cont_Par_7`, `7Networks_RH_Cont_Par_8`, `7Networks_RH_Cont_Par_9`, `7Networks_RH_Cont_Par_10`, `7Networks_RH_Cont_Par_11`, `7Networks_RH_Cont_Par_12`, `7Networks_RH_Cont_Par_13`, `7Networks_RH_Cont_Par_14`, `7Networks_RH_Cont_Par_15`, `7Networks_RH_Cont_Par_16`, `7Networks_RH_Cont_Par_17`, `7Networks_RH_Cont_Temp_1`, `7Networks_RH_Cont_Temp_2`, `7Networks_RH_Cont_Temp_3`, `7Networks_RH_Cont_Temp_4`, `7Networks_RH_Cont_PFCv_1`, `7Networks_RH_Cont_PFCv_2`, `7Networks_RH_Cont_PFCl_1`, `7Networks_RH_Cont_PFCl_2`, `7Networks_RH_Cont_PFCl_3`, `7Networks_RH_Cont_PFCl_4`, `7Networks_RH_Cont_PFCl_5`, `7Networks_RH_Cont_PFCl_6`, `7Networks_RH_Cont_PFCl_7`, `7Networks_RH_Cont_PFCl_8`, `7Networks_RH_Cont_PFCl_9`, `7Networks_RH_Cont_PFCl_10`, `7Networks_RH_Cont_PFCl_11`, `7Networks_RH_Cont_PFCl_12`, `7Networks_RH_Cont_PFCl_13`, `7Networks_RH_Cont_PFCl_14`, `7Networks_RH_Cont_PFCl_15`, `7Networks_RH_Cont_PFCl_16`, `7Networks_RH_Cont_PFCl_17`, `7Networks_RH_Cont_PFCl_18`, `7Networks_RH_Cont_PFCl_19`, `7Networks_RH_Cont_PFCl_20`, `7Networks_RH_Cont_PFCl_21`, `7Networks_RH_Cont_PFCl_22`, `7Networks_RH_Cont_PFCl_23`, `7Networks_RH_Cont_PFCl_24`, `7Networks_RH_Cont_PFCl_25`, `7Networks_RH_Cont_PFCl_26`, `7Networks_RH_Cont_PFCl_27`, `7Networks_RH_Cont_PFCl_28`, `7Networks_RH_Cont_PFCl_29`, `7Networks_RH_Cont_PFCl_30`, `7Networks_RH_Cont_PFCl_31`, `7Networks_RH_Cont_PFCl_32`, `7Networks_RH_Cont_PFCl_33`, `7Networks_RH_Cont_PFCl_34`, `7Networks_RH_Cont_pCun_1`, `7Networks_RH_Cont_pCun_3`, `7Networks_RH_Cont_pCun_5`, `7Networks_RH_Cont_Cing_1`, `7Networks_RH_Cont_Cing_2`, `7Networks_RH_Cont_Cing_3`, `7Networks_RH_Cont_Cing_4`, `7Networks_RH_Cont_Cing_5`, `7Networks_RH_Cont_PFCmp_1`, `7Networks_RH_Cont_PFCmp_2`, `7Networks_RH_Cont_PFCmp_3`, `7Networks_RH_Cont_PFCmp_4`, `7Networks_RH_Cont_PFCmp_5`, `7Networks_RH_Default_Par_1`, `7Networks_RH_Default_Par_2`, `7Networks_RH_Default_Par_3`, `7Networks_RH_Default_Par_4`, `7Networks_RH_Default_Par_5`, `7Networks_RH_Default_Par_6`, `7Networks_RH_Default_Par_7`, `7Networks_RH_Default_Par_8`, `7Networks_RH_Default_Par_9`, `7Networks_RH_Default_Par_10`, `7Networks_RH_Default_Par_11`, `7Networks_RH_Default_Par_12`, `7Networks_RH_Default_Par_13`, `7Networks_RH_Default_Par_14`, `7Networks_RH_Default_Par_15`, `7Networks_RH_Default_Par_16`, `7Networks_RH_Default_Temp_1`, `7Networks_RH_Default_Temp_2`, `7Networks_RH_Default_Temp_3`, `7Networks_RH_Default_Temp_4`, `7Networks_RH_Default_Temp_5`, `7Networks_RH_Default_Temp_6`, `7Networks_RH_Default_Temp_7`, `7Networks_RH_Default_Temp_8`, `7Networks_RH_Default_Temp_9`, `7Networks_RH_Default_Temp_10`, `7Networks_RH_Default_Temp_11`, `7Networks_RH_Default_Temp_12`, `7Networks_RH_Default_Temp_13`, `7Networks_RH_Default_Temp_14`, `7Networks_RH_Default_Temp_15`, `7Networks_RH_Default_Temp_16`, `7Networks_RH_Default_Temp_17`, `7Networks_RH_Default_Temp_18`, `7Networks_RH_Default_PFCv_1`, `7Networks_RH_Default_PFCv_2`, `7Networks_RH_Default_PFCv_3`, `7Networks_RH_Default_PFCv_4`, `7Networks_RH_Default_PFCv_5`, `7Networks_RH_Default_PFCv_6`, `7Networks_RH_Default_PFCv_7`, `7Networks_RH_Default_PFCv_8`, `7Networks_RH_Default_PFCv_9`, `7Networks_RH_Default_PFCv_10`, `7Networks_RH_Default_PFCdPFCm_1`, `7Networks_RH_Default_PFCdPFCm_2`, `7Networks_RH_Default_PFCdPFCm_3`, `7Networks_RH_Default_PFCdPFCm_4`, `7Networks_RH_Default_PFCdPFCm_5`, `7Networks_RH_Default_PFCdPFCm_6`, `7Networks_RH_Default_PFCdPFCm_7`, `7Networks_RH_Default_PFCdPFCm_8`, `7Networks_RH_Default_PFCdPFCm_9`, `7Networks_RH_Default_PFCdPFCm_10`, `7Networks_RH_Default_PFCdPFCm_11`, `7Networks_RH_Default_PFCdPFCm_12`, `7Networks_RH_Default_PFCdPFCm_13`, `7Networks_RH_Default_PFCdPFCm_14`, `7Networks_RH_Default_PFCdPFCm_15`, `7Networks_RH_Default_PFCdPFCm_16`, `7Networks_RH_Default_PFCdPFCm_17`, `7Networks_RH_Default_PFCdPFCm_18`, `7Networks_RH_Default_PFCdPFCm_19`, `7Networks_RH_Default_PFCdPFCm_20`, `7Networks_RH_Default_PFCdPFCm_21`, `7Networks_RH_Default_PFCdPFCm_22`, `7Networks_RH_Default_PFCdPFCm_23`, `7Networks_RH_Default_PFCdPFCm_24`, `7Networks_RH_Default_pCunPCC_1`, `7Networks_RH_Default_pCunPCC_2`, `7Networks_RH_Default_pCunPCC_3`, `7Networks_RH_Default_pCunPCC_4`, `7Networks_RH_Default_pCunPCC_5`, `7Networks_RH_Default_pCunPCC_6`, `7Networks_RH_Default_pCunPCC_7`, `7Networks_RH_Default_pCunPCC_8`, `7Networks_RH_Default_pCunPCC_9`, `7Networks_RH_Default_pCunPCC_10`, `7Networks_RH_Default_pCunPCC_11`, `7Networks_RH_Default_pCunPCC_12`, `7Networks_RH_Default_pCunPCC_13`, `7Networks_RH_Default_pCunPCC_14`, `7Networks_RH_Default_pCunPCC_15`, `7Networks_RH_Default_pCunPCC_16`, `7Networks_RH_Default_pCunPCC_17`, `7Networks_RH_Default_pCunPCC_18`, `7Networks_RH_Cont_pCun_2`, `7Networks_RH_Cont_pCun_4`

### Brainnetome

from diffusion MRI connectivity. 210 regions. [Fan et al., 2016](https://doi.org/10.1093/cercor/bhw157)

<figure class="yab-one" markdown="span">
![Brainnetome, numbered](assets/resources/cortical-brainnetome.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='brainnetome', views=['left_lateral', 'left_medial'],
                  style='toon', labels=True, label_style='numbers')
```

??? note "the 210 region names of `brainnetome`"

    `A8m_L`, `A8m_R`, `A8dl_L`, `A8dl_R`, `A9l_L`, `A9l_R`, `A6dl_L`, `A6dl_R`, `A6m_L`, `A6m_R`, `A9m_L`, `A9m_R`, `A10m_L`, `A10m_R`, `A9-46d_L`, `A9-46d_R`, `IFJ_L`, `IFJ_R`, `A46_L`, `A46_R`, `A9-46v_L`, `A9-46v_R`, `A8vl_L`, `A8vl_R`, `A6vl_L`, `A6vl_R`, `A10l_L`, `A10l_R`, `A44d_L`, `A44d_R`, `IFS_L`, `IFS_R`, `A45c_L`, `A45c_R`, `A45r_L`, `A45r_R`, `A44op_L`, `A44op_R`, `A44v_L`, `A44v_R`, `A14m_L`, `A14m_R`, `A12-47o_L`, `A12-47o_R`, `A11l_L`, `A11l_R`, `A11m_L`, `A11m_R`, `A13_L`, `A13_R`, `A12-47l_L`, `A12-47l_R`, `A4hf_L`, `A4hf_R`, `A6cdl_L`, `A6cdl_R`, `A4ul_L`, `A4ul_R`, `A4t_L`, `A4t_R`, `A4tl_L`, `A4tl_R`, `A6cvl_L`, `A6cvl_R`, `A1-2-3ll_L`, `A1-2-3ll_R`, `A4ll_L`, `A4ll_R`, `A38m_L`, `A38m_R`, `A41-42_L`, `A41-42_R`, `TE1.0-TE1.2_L`, `TE1.0-TE1.2_R`, `A22c_L`, `A22c_R`, `A38l_L`, `A38l_R`, `A22r_L`, `A22r_R`, `A21c_L`, `A21c_R`, `A21r_L`, `A21r_R`, `A37dl_L`, `A37dl_R`, `aSTS_L`, `aSTS_R`, `A20iv_L`, `A20iv_R`, `A37elv_L`, `A37elv_R`, `A20r_L`, `A20r_R`, `A20il_L`, `A20il_R`, `A37vl_L`, `A37vl_R`, `A20cl_L`, `A20cl_R`, `A20cv_L`, `A20cv_R`, `A20rv_L`, `A20rv_R`, `A37mv_L`, `A37mv_R`, `A37lv_L`, `A37lv_R`, `A35-36r_L`, `A35-36r_R`, `A35-36c_L`, `A35-36c_R`, `TL_L`, `TL_R`, `A28-34_L`, `A28-34_R`, `TI_L`, `TI_R`, `TH_L`, `TH_R`, `rpSTS_L`, `rpSTS_R`, `cpSTS_L`, `cpSTS_R`, `A7r_L`, `A7r_R`, `A7c_L`, `A7c_R`, `A5l_L`, `A5l_R`, `A7pc_L`, `A7pc_R`, `A7ip_L`, `A7ip_R`, `A39c_L`, `A39c_R`, `A39rd_L`, `A39rd_R`, `A40rd_L`, `A40rd_R`, `A40c_L`, `A40c_R`, `A39rv_L`, `A39rv_R`, `A40rv_L`, `A40rv_R`, `A7m_L`, `A7m_R`, `A5m_L`, `A5m_R`, `dmPOS_L`, `dmPOS_R`, `A31_L`, `A31_R`, `A1-2-3ulhf_L`, `A1-2-3ulhf_R`, `A1-2-3tonIa_L`, `A1-2-3tonIa_R`, `A2_L`, `A2_R`, `A1-2-3tru_L`, `A1-2-3tru_R`, `G_L`, `G_R`, `vIa_L`, `vIa_R`, `dIa_L`, `dIa_R`, `vId-vIg_L`, `vId-vIg_R`, `dIg_L`, `dIg_R`, `dId_L`, `dId_R`, `A23d_L`, `A23d_R`, `A24rv_L`, `A24rv_R`, `A32p_L`, `A32p_R`, `A23v_L`, `A23v_R`, `A24cd_L`, `A24cd_R`, `A23c_L`, `A23c_R`, `A32sg_L`, `A32sg_R`, `cLinG_L`, `cLinG_R`, `rCunG_L`, `rCunG_R`, `cCunG_L`, `cCunG_R`, `rLinG_L`, `rLinG_R`, `vmPOS_L`, `vmPOS_R`, `mOccG_L`, `mOccG_R`, `V5-MT+_L`, `V5-MT+_R`, `OPC_L`, `OPC_R`, `iOccG_L`, `iOccG_R`, `msOccG_L`, `msOccG_R`, `lsOccG_L`, `lsOccG_R`

### AAL3

the cortical regions of AAL3. 86 regions. [Rolls et al., 2020](https://doi.org/10.1016/j.neuroimage.2019.116189), [Tzourio-Mazoyer et al., 2002](https://doi.org/10.1006/nimg.2001.0978)

<figure class="yab-one" markdown="span">
![AAL3, numbered](assets/resources/cortical-aal3.webp){ loading=lazy }
<figcaption>left hemisphere</figcaption>
</figure>

```python
yab.plot_cortical(atlas='aal3', views=['left_lateral', 'left_medial'], style='toon',
                  labels=True, label_style='numbers')
```

??? note "the 86 region names of `aal3`"

    `Precentral_L`, `Precentral_R`, `Frontal_Sup_2_L`, `Frontal_Sup_2_R`, `Frontal_Mid_2_L`, `Frontal_Mid_2_R`, `Frontal_Inf_Oper_L`, `Frontal_Inf_Oper_R`, `Frontal_Inf_Tri_L`, `Frontal_Inf_Tri_R`, `Frontal_Inf_Orb_2_L`, `Frontal_Inf_Orb_2_R`, `Rolandic_Oper_L`, `Rolandic_Oper_R`, `Supp_Motor_Area_L`, `Supp_Motor_Area_R`, `Olfactory_L`, `Olfactory_R`, `Frontal_Sup_Medial_L`, `Frontal_Sup_Medial_R`, `Frontal_Med_Orb_L`, `Frontal_Med_Orb_R`, `Rectus_L`, `Rectus_R`, `OFCmed_L`, `OFCmed_R`, `OFCant_L`, `OFCant_R`, `OFCpost_L`, `OFCpost_R`, `OFClat_L`, `OFClat_R`, `Insula_L`, `Insula_R`, `Cingulate_Mid_L`, `Cingulate_Mid_R`, `Cingulate_Post_L`, `Cingulate_Post_R`, `ParaHippocampal_L`, `ParaHippocampal_R`, `Calcarine_L`, `Calcarine_R`, `Cuneus_L`, `Cuneus_R`, `Lingual_L`, `Lingual_R`, `Occipital_Sup_L`, `Occipital_Sup_R`, `Occipital_Mid_L`, `Occipital_Mid_R`, `Occipital_Inf_L`, `Occipital_Inf_R`, `Fusiform_L`, `Fusiform_R`, `Postcentral_L`, `Postcentral_R`, `Parietal_Sup_L`, `Parietal_Sup_R`, `Parietal_Inf_L`, `Parietal_Inf_R`, `SupraMarginal_L`, `SupraMarginal_R`, `Angular_L`, `Angular_R`, `Precuneus_L`, `Precuneus_R`, `Paracentral_Lobule_L`, `Paracentral_Lobule_R`, `Heschl_L`, `Heschl_R`, `Temporal_Sup_L`, `Temporal_Sup_R`, `Temporal_Pole_Sup_L`, `Temporal_Pole_Sup_R`, `Temporal_Mid_L`, `Temporal_Mid_R`, `Temporal_Pole_Mid_L`, `Temporal_Pole_Mid_R`, `Temporal_Inf_L`, `Temporal_Inf_R`, `ACC_sub_L`, `ACC_sub_R`, `ACC_pre_L`, `ACC_pre_R`, `ACC_sup_L`, `ACC_sup_R`

## subcortex

pass the name to `atlas=` in `plot_subcortical`, or in `plot_connectome` for the node positions. the pictures use `bmesh=None` to leave out the brain around the regions.

### FreeSurfer aseg

thalamus, caudate, putamen, pallidum, hippocampus, amygdala and accumbens. 14 regions. [Fischl et al., 2002](https://doi.org/10.1016/S0896-6273(02)00569-X)

![FreeSurfer aseg, numbered](assets/resources/subcortical-aseg.webp){ loading=lazy }

```python
yab.plot_subcortical(atlas='aseg', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

??? note "the 14 region names of `aseg`"

    `Left-Thalamus`, `Left-Caudate`, `Left-Putamen`, `Left-Pallidum`, `Left-Hippocampus`, `Left-Amygdala`, `Left-Accumbens-area`, `Right-Thalamus`, `Right-Caudate`, `Right-Putamen`, `Right-Pallidum`, `Right-Hippocampus`, `Right-Amygdala`, `Right-Accumbens-area`

### Tian (Melbourne subcortex)

from resting-state fMRI, in four scales; each scale splits the regions of the one before. [Tian et al., 2020](https://doi.org/10.1038/s41593-020-00711-6)

<figure class="yab-one" markdown="span">
![Tian (Melbourne subcortex), numbered](assets/resources/subcortical-tian2020_s3.webp){ loading=lazy }
<figcaption><code>atlas='tian2020_s3'</code>, 50 regions</figcaption>
</figure>

```python
yab.plot_subcortical(atlas='tian2020_s3', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

the other scales:

<div class="yab-variants" markdown>

<figure markdown="span">
![Tian (Melbourne subcortex), tian2020_s1](assets/resources/s/subcortical-tian2020_s1.webp){ loading=lazy .yab-zoom data-big="../subcortical-tian2020_s1.webp" }
<figcaption><code>atlas='tian2020_s1'</code>, 16 regions</figcaption>
</figure>

<figure markdown="span">
![Tian (Melbourne subcortex), tian2020_s2](assets/resources/s/subcortical-tian2020_s2.webp){ loading=lazy .yab-zoom data-big="../subcortical-tian2020_s2.webp" }
<figcaption><code>atlas='tian2020_s2'</code>, 32 regions</figcaption>
</figure>

<figure markdown="span">
![Tian (Melbourne subcortex), tian2020_s4](assets/resources/s/subcortical-tian2020_s4.webp){ loading=lazy .yab-zoom data-big="../subcortical-tian2020_s4.webp" }
<figcaption><code>atlas='tian2020_s4'</code>, 54 regions</figcaption>
</figure>

</div>

??? note "the 16 region names of `tian2020_s1`"

    `HIP-rh`, `AMY-rh`, `pTHA-rh`, `aTHA-rh`, `NAc-rh`, `GP-rh`, `PUT-rh`, `CAU-rh`, `HIP-lh`, `AMY-lh`, `pTHA-lh`, `aTHA-lh`, `NAc-lh`, `GP-lh`, `PUT-lh`, `CAU-lh`

??? note "the 32 region names of `tian2020_s2`"

    `aHIP-rh`, `pHIP-rh`, `lAMY-rh`, `mAMY-rh`, `THA-DP-rh`, `THA-VP-rh`, `THA-VA-rh`, `THA-DA-rh`, `NAc-shell-rh`, `NAc-core-rh`, `pGP-rh`, `aGP-rh`, `aPUT-rh`, `pPUT-rh`, `aCAU-rh`, `pCAU-rh`, `aHIP-lh`, `pHIP-lh`, `lAMY-lh`, `mAMY-lh`, `THA-DP-lh`, `THA-VP-lh`, `THA-VA-lh`, `THA-DA-lh`, `NAc-shell-lh`, `NAc-core-lh`, `pGP-lh`, `aGP-lh`, `aPUT-lh`, `pPUT-lh`, `aCAU-lh`, `pCAU-lh`

??? note "the 50 region names of `tian2020_s3`"

    `HIP-head-m-rh`, `HIP-head-l-rh`, `HIP-body-rh`, `HIP-tail-rh`, `THA-VPm-rh`, `THA-VPl-rh`, `THA-VAi-rh`, `THA-VAs-rh`, `THA-DAm-rh`, `THA-DAl-rh`, `PUT-VA-rh`, `PUT-DA-rh`, `PUT-VP-rh`, `PUT-DP-rh`, `CAU-VA-rh`, `CAU-DA-rh`, `CAU-body-rh`, `CAU-tail-rh`, `lAMY-rh`, `mAMY-rh`, `THA-DP-rh`, `NAc-shell-rh`, `NAc-core-rh`, `pGP-rh`, `aGP-rh`, `HIP-head-m-lh`, `HIP-head-l-lh`, `HIP-body-lh`, `HIP-tail-lh`, `THA-VPm-lh`, `THA-VPl-lh`, `THA-VAi-lh`, `THA-VAs-lh`, `THA-DAm-lh`, `THA-DAl-lh`, `PUT-VA-lh`, `PUT-DA-lh`, `PUT-VP-lh`, `PUT-DP-lh`, `CAU-VA-lh`, `CAU-DA-lh`, `CAU-body-lh`, `CAU-tail-lh`, `lAMY-lh`, `mAMY-lh`, `THA-DP-lh`, `NAc-shell-lh`, `NAc-core-lh`, `pGP-lh`, `aGP-lh`

??? note "the 54 region names of `tian2020_s4`"

    `HIP-head-m1-rh`, `HIP-head-m2-rh`, `THA-VAip-rh`, `THA-VAia-rh`, `HIP-head-l-rh`, `HIP-body-rh`, `HIP-tail-rh`, `THA-VPm-rh`, `THA-VPl-rh`, `THA-VAs-rh`, `THA-DAm-rh`, `THA-DAl-rh`, `PUT-VA-rh`, `PUT-DA-rh`, `PUT-VP-rh`, `PUT-DP-rh`, `CAU-VA-rh`, `CAU-DA-rh`, `CAU-body-rh`, `CAU-tail-rh`, `lAMY-rh`, `mAMY-rh`, `THA-DP-rh`, `NAc-shell-rh`, `NAc-core-rh`, `pGP-rh`, `aGP-rh`, `HIP-head-m1-lh`, `HIP-head-m2-lh`, `THA-VAip-lh`, `THA-VAia-lh`, `HIP-head-l-lh`, `HIP-body-lh`, `HIP-tail-lh`, `THA-VPm-lh`, `THA-VPl-lh`, `THA-VAs-lh`, `THA-DAm-lh`, `THA-DAl-lh`, `PUT-VA-lh`, `PUT-DA-lh`, `PUT-VP-lh`, `PUT-DP-lh`, `CAU-VA-lh`, `CAU-DA-lh`, `CAU-body-lh`, `CAU-tail-lh`, `lAMY-lh`, `mAMY-lh`, `THA-DP-lh`, `NAc-shell-lh`, `NAc-core-lh`, `pGP-lh`, `aGP-lh`

### MuSus-100

deep brain nuclei and thalamic nuclei, together or apart. [He et al., 2023](https://doi.org/10.1007/s00429-022-02547-1)

<figure class="yab-one" markdown="span">
![MuSus-100, numbered](assets/resources/subcortical-musus100.webp){ loading=lazy }
<figcaption><code>atlas='musus100'</code>, 84 regions</figcaption>
</figure>

```python
yab.plot_subcortical(atlas='musus100', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

the two parts on their own:

<div class="yab-variants" markdown>

<figure markdown="span">
![MuSus-100, musus100_dbn](assets/resources/s/subcortical-musus100_dbn.webp){ loading=lazy .yab-zoom data-big="../subcortical-musus100_dbn.webp" }
<figcaption><code>atlas='musus100_dbn'</code>, 20 deep brain nuclei</figcaption>
</figure>

<figure markdown="span">
![MuSus-100, musus100_tha](assets/resources/s/subcortical-musus100_tha.webp){ loading=lazy .yab-zoom data-big="../subcortical-musus100_tha.webp" }
<figcaption><code>atlas='musus100_tha'</code>, 64 thalamic nuclei</figcaption>
</figure>

</div>

??? note "the 84 region names of `musus100`"

    `L-pf`, `R-pf`, `L-pc`, `R-pc`, `L-Ce`, `R-Ce`, `L-Pu.l`, `R-Pu.l`, `L-Pu.m`, `R-Pu.m`, `L-Pu.o.v`, `R-Pu.o.v`, `L-V.c`, `R-V.c`, `L-Li`, `R-Li`, `L-V.i.m`, `R-V.i.m`, `L-V.o.p`, `R-V.o.p`, `L-V.o.a`, `R-V.o.a`, `L-V.o.i`, `R-V.o.i`, `L-Lpo`, `R-Lpo`, `L-Fa`, `R-Fa`, `L-T.mth`, `R-T.mth`, `L-mc_in_Lpo`, `R-mc_in_Lpo`, `L-La.m.o`, `R-La.m.o`, `L-S.pv`, `R-S.pv`, `L-mc_in_Ce`, `R-mc_in_Ce`, `L-F.M`, `R-F.M`, `L-V.o.m`, `R-V.o.m`, `L-Pu.ol`, `R-Pu.ol`, `L-Pu.om`, `R-Pu.om`, `L-Pu.sf`, `R-Pu.sf`, `L-D.c`, `R-D.c`, `L-D.im`, `R-D.im`, `L-D.o`, `R-D.o`, `L-M`, `R-M`, `L-A.pr`, `R-A.pr`, `L-CL`, `R-CL`, `L-La.m.ip`, `R-La.m.ip`, `L-LMM`, `R-LMM`, `R-Cau`, `L-Cau`, `R-Pu`, `L-Pu`, `R-GPe`, `L-GPe`, `R-NAcc`, `L-NAcc`, `R-SNc`, `L-SNc`, `R-SNr`, `L-SNr`, `R-RN`, `L-RN`, `R-VP`, `L-VP`, `R-GPi`, `L-GPi`, `R-STN`, `L-STN`

??? note "the 20 region names of `musus100_dbn`"

    `R-Cau`, `L-Cau`, `R-Pu`, `L-Pu`, `R-GPe`, `L-GPe`, `R-NAcc`, `L-NAcc`, `R-SNc`, `L-SNc`, `R-SNr`, `L-SNr`, `R-RN`, `L-RN`, `R-VP`, `L-VP`, `R-GPi`, `L-GPi`, `R-STN`, `L-STN`

??? note "the 64 region names of `musus100_tha`"

    `L-pf`, `R-pf`, `L-pc`, `R-pc`, `L-Ce`, `R-Ce`, `L-Pu.l`, `R-Pu.l`, `L-Pu.m`, `R-Pu.m`, `L-Pu.o.v`, `R-Pu.o.v`, `L-V.c`, `R-V.c`, `L-Li`, `R-Li`, `L-V.i.m`, `R-V.i.m`, `L-V.o.p`, `R-V.o.p`, `L-V.o.a`, `R-V.o.a`, `L-V.o.i`, `R-V.o.i`, `L-Lpo`, `R-Lpo`, `L-Fa`, `R-Fa`, `L-T.mth`, `R-T.mth`, `L-mc_in_Lpo`, `R-mc_in_Lpo`, `L-La.m.o`, `R-La.m.o`, `L-S.pv`, `R-S.pv`, `L-mc_in_Ce`, `R-mc_in_Ce`, `L-F.M`, `R-F.M`, `L-V.o.m`, `R-V.o.m`, `L-Pu.ol`, `R-Pu.ol`, `L-Pu.om`, `R-Pu.om`, `L-Pu.sf`, `R-Pu.sf`, `L-D.c`, `R-D.c`, `L-D.im`, `R-D.im`, `L-D.o`, `R-D.o`, `L-M`, `R-M`, `L-A.pr`, `R-A.pr`, `L-CL`, `R-CL`, `L-La.m.ip`, `R-La.m.ip`, `L-LMM`, `R-LMM`

### CIT168

with small nuclei such as the substantia nigra, red nucleus, subthalamic nucleus and hypothalamus. 32 regions. [Pauli et al., 2018](https://doi.org/10.1038/sdata.2018.63)

![CIT168, numbered](assets/resources/subcortical-cit168.webp){ loading=lazy }

```python
yab.plot_subcortical(atlas='cit168', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

??? note "the 32 region names of `cit168`"

    `Pu_L`, `Pu_R`, `Ca_L`, `Ca_R`, `NAC_L`, `NAC_R`, `EXA_L`, `EXA_R`, `GPe_L`, `GPe_R`, `GPi_L`, `GPi_R`, `SNc_L`, `SNc_R`, `RN_L`, `RN_R`, `SNr_L`, `SNr_R`, `PBP_L`, `PBP_R`, `VTA_L`, `VTA_R`, `VeP_L`, `VeP_R`, `HN_L`, `HN_R`, `HTH_L`, `HTH_R`, `MN_L`, `MN_R`, `STH_L`, `STH_R`

### Brainnetome subcortex

subregions of the amygdala, hippocampus, basal ganglia and thalamus. 36 regions. [Fan et al., 2016](https://doi.org/10.1093/cercor/bhw157)

![Brainnetome subcortex, numbered](assets/resources/subcortical-brainnetome_sc.webp){ loading=lazy }

```python
yab.plot_subcortical(atlas='brainnetome_sc', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

??? note "the 36 region names of `brainnetome_sc`"

    `mAmyg_L`, `mAmyg_R`, `lAmyg_L`, `lAmyg_R`, `rHipp_L`, `rHipp_R`, `cHipp_L`, `cHipp_R`, `vCa_L`, `vCa_R`, `GP_L`, `GP_R`, `NAC_L`, `NAC_R`, `vmPu_L`, `vmPu_R`, `dCa_L`, `dCa_R`, `dlPu_L`, `dlPu_R`, `mPFtha_L`, `mPFtha_R`, `mPMtha_L`, `mPMtha_R`, `Stha_L`, `Stha_R`, `rTtha_L`, `rTtha_R`, `PPtha_L`, `PPtha_R`, `Otha_L`, `Otha_R`, `cTtha_L`, `cTtha_R`, `lPFtha_L`, `lPFtha_R`

### AAL3 subcortex

the hippocampus, amygdala, basal ganglia, thalamic nuclei, brainstem nuclei and cerebellum; aal3_nocer leaves out the 26 cerebellar regions. [Rolls et al., 2020](https://doi.org/10.1016/j.neuroimage.2019.116189), [Tzourio-Mazoyer et al., 2002](https://doi.org/10.1006/nimg.2001.0978)

<figure class="yab-one" markdown="span">
![AAL3 subcortex, numbered](assets/resources/subcortical-aal3.webp){ loading=lazy }
<figcaption><code>atlas='aal3'</code>, 80 regions</figcaption>
</figure>

```python
yab.plot_subcortical(atlas='aal3', views=['superior', 'inferior'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

without the cerebellum:

<div class="yab-variants" markdown>

<figure markdown="span">
![AAL3 subcortex, aal3_nocer](assets/resources/s/subcortical-aal3_nocer.webp){ loading=lazy .yab-zoom data-big="../subcortical-aal3_nocer.webp" }
<figcaption><code>atlas='aal3_nocer'</code>, 54 regions</figcaption>
</figure>

</div>

??? note "the 80 region names of `aal3`"

    `Hippocampus_L`, `Hippocampus_R`, `Amygdala_L`, `Amygdala_R`, `Caudate_L`, `Caudate_R`, `Putamen_L`, `Putamen_R`, `Pallidum_L`, `Pallidum_R`, `Cerebellum_Crus1_L`, `Cerebellum_Crus1_R`, `Cerebellum_Crus2_L`, `Cerebellum_Crus2_R`, `Cerebellum_3_L`, `Cerebellum_3_R`, `Cerebellum_4_5_L`, `Cerebellum_4_5_R`, `Cerebellum_6_L`, `Cerebellum_6_R`, `Cerebellum_7b_L`, `Cerebellum_7b_R`, `Cerebellum_8_L`, `Cerebellum_8_R`, `Cerebellum_9_L`, `Cerebellum_9_R`, `Cerebellum_10_L`, `Cerebellum_10_R`, `Vermis_1_2`, `Vermis_3`, `Vermis_4_5`, `Vermis_6`, `Vermis_7`, `Vermis_8`, `Vermis_9`, `Vermis_10`, `Thal_AV_L`, `Thal_AV_R`, `Thal_LP_L`, `Thal_LP_R`, `Thal_VA_L`, `Thal_VA_R`, `Thal_VL_L`, `Thal_VL_R`, `Thal_VPL_L`, `Thal_VPL_R`, `Thal_IL_L`, `Thal_IL_R`, `Thal_Re_L`, `Thal_Re_R`, `Thal_MDm_L`, `Thal_MDm_R`, `Thal_MDl_L`, `Thal_MDl_R`, `Thal_LGN_L`, `Thal_LGN_R`, `Thal_MGN_L`, `Thal_MGN_R`, `Thal_PuI_L`, `Thal_PuI_R`, `Thal_PuM_L`, `Thal_PuM_R`, `Thal_PuA_L`, `Thal_PuA_R`, `Thal_PuL_L`, `Thal_PuL_R`, `N_Acc_L`, `N_Acc_R`, `VTA_L`, `VTA_R`, `SN_pc_L`, `SN_pc_R`, `SN_pr_L`, `SN_pr_R`, `Red_N_L`, `Red_N_R`, `LC_L`, `LC_R`, `Raphe_D`, `Raphe_M`

??? note "the 54 region names of `aal3_nocer`"

    `Hippocampus_L`, `Hippocampus_R`, `Amygdala_L`, `Amygdala_R`, `Caudate_L`, `Caudate_R`, `Putamen_L`, `Putamen_R`, `Pallidum_L`, `Pallidum_R`, `Thal_AV_L`, `Thal_AV_R`, `Thal_LP_L`, `Thal_LP_R`, `Thal_VA_L`, `Thal_VA_R`, `Thal_VL_L`, `Thal_VL_R`, `Thal_VPL_L`, `Thal_VPL_R`, `Thal_IL_L`, `Thal_IL_R`, `Thal_Re_L`, `Thal_Re_R`, `Thal_MDm_L`, `Thal_MDm_R`, `Thal_MDl_L`, `Thal_MDl_R`, `Thal_LGN_L`, `Thal_LGN_R`, `Thal_MGN_L`, `Thal_MGN_R`, `Thal_PuI_L`, `Thal_PuI_R`, `Thal_PuM_L`, `Thal_PuM_R`, `Thal_PuA_L`, `Thal_PuA_R`, `Thal_PuL_L`, `Thal_PuL_R`, `N_Acc_L`, `N_Acc_R`, `VTA_L`, `VTA_R`, `SN_pc_L`, `SN_pc_R`, `SN_pr_L`, `SN_pr_R`, `Red_N_L`, `Red_N_R`, `LC_L`, `LC_R`, `Raphe_D`, `Raphe_M`

## cerebellum and brainstem

these go to `atlas=` in `plot_subcortical` too. to draw them inside the brain, use a mesh with the cerebellum and brainstem, such as `bmesh='midthickness_cb'` ([brain meshes](#brain-meshes)).

### Diedrichsen cerebellum

the cerebellar lobules with the vermis, and the dentate and interposed nuclei. 32 regions. [Diedrichsen et al., 2009](https://doi.org/10.1016/j.neuroimage.2009.01.045), [Diedrichsen et al., 2011](https://doi.org/10.1016/j.neuroimage.2010.10.035)

![Diedrichsen cerebellum, numbered](assets/resources/subcortical-diedrichsen2009.webp){ loading=lazy }

```python
yab.plot_subcortical(atlas='diedrichsen2009', views=['posterior', 'anterior'],
                     bmesh=None, style='toon', labels=True, label_style='numbers')
```

??? note "the 32 region names of `diedrichsen2009`"

    `Left_I_IV`, `Right_I_IV`, `Left_V`, `Right_V`, `Left_VI`, `Vermis_VI`, `Right_VI`, `Left_CrusI`, `Vermis_CrusI`, `Right_CrusI`, `Left_CrusII`, `Vermis_CrusII`, `Right_CrusII`, `Left_VIIb`, `Vermis_VIIb`, `Right_VIIb`, `Left_VIIIa`, `Vermis_VIIIa`, `Right_VIIIa`, `Left_VIIIb`, `Vermis_VIIIb`, `Right_VIIIb`, `Left_IX`, `Vermis_IX`, `Right_IX`, `Left_X`, `Vermis_X`, `Right_X`, `Left_Dentate`, `Right_Dentate`, `Left_Interposed`, `Right_Interposed`

### Harvard ascending arousal network

brainstem nuclei of the ascending arousal network (version 2.0). 16 regions. [Edlow et al., 2012](https://doi.org/10.1097/NEN.0b013e3182588293), [Edlow & Kinney, 2023](https://doi.org/10.5061/dryad.zw3r228d2)

![Harvard ascending arousal network, numbered](assets/resources/subcortical-aan.webp){ loading=lazy }

```python
yab.plot_subcortical(atlas='aan', views=['anterior', 'left_lateral'], bmesh=None,
                     style='toon', labels=True, label_style='numbers')
```

??? note "the 16 region names of `aan`"

    `DR`, `MnR`, `PAG`, `VTA`, `Left-LC`, `Left-LDTg`, `Left-mRt`, `Left-PBC`, `Left-PnO`, `Left-PTg`, `Right-LC`, `Right-LDTg`, `Right-mRt`, `Right-PBC`, `Right-PnO`, `Right-PTg`

## white matter tracts

pass the name to `atlas=` in `plot_tracts`, or in `project_vol2tract_atlas` to sample a volume along each tract. each set comes in sizes: fewer streamlines per tract draw faster.

### XTRACT

42 tracts, tracked with the XTRACT protocols on a population-average template. [Warrington et al., 2020](https://doi.org/10.1016/j.neuroimage.2020.116923), [Lv et al., 2022](https://doi.org/10.1002/mrm.29496), [Tournier et al., 2019](https://doi.org/10.1016/j.neuroimage.2019.116137)

<figure class="yab-one" markdown="span">
![XTRACT, numbered](assets/resources/tracts-xtract_small.webp){ loading=lazy }
<figcaption><code>atlas='xtract_small'</code>, 250 streamlines per tract</figcaption>
</figure>

```python
yab.plot_tracts(atlas='xtract_small', views=['superior', 'inferior'], style='toon',
                labels=True, label_style='numbers')
```

the other sizes:

<div class="yab-variants" markdown>

<figure markdown="span">
![XTRACT, xtract_tiny](assets/resources/s/tracts-xtract_tiny.webp){ loading=lazy .yab-zoom data-big="../tracts-xtract_tiny.webp" }
<figcaption><code>atlas='xtract_tiny'</code>, 100 streamlines per tract</figcaption>
</figure>

<figure markdown="span">
![XTRACT, xtract_medium](assets/resources/s/tracts-xtract_medium.webp){ loading=lazy .yab-zoom data-big="../tracts-xtract_medium.webp" }
<figcaption><code>atlas='xtract_medium'</code>, 500 streamlines per tract</figcaption>
</figure>

<figure markdown="span">
![XTRACT, xtract_large](assets/resources/s/tracts-xtract_large.webp){ loading=lazy .yab-zoom data-big="../tracts-xtract_large.webp" }
<figcaption><code>atlas='xtract_large'</code>, 1000 streamlines per tract</figcaption>
</figure>

</div>

??? note "the 42 tract names (all sizes)"

    `AC`, `AF_L`, `AF_R`, `AR_L`, `AR_R`, `ATR_L`, `ATR_R`, `CST_L`, `CST_R`, `Cing_Dorsal_L`, `Cing_Dorsal_R`, `Cing_PeriGen_L`, `Cing_PeriGen_R`, `Cing_Temp_L`, `Cing_Temp_R`, `FAT_L`, `FAT_R`, `FMaj`, `FMin`, `Fornix_L`, `Fornix_R`, `IFOF_L`, `IFOF_R`, `ILF_L`, `ILF_R`, `MCP`, `MdLF_L`, `MdLF_R`, `OR_L`, `OR_R`, `SLF1_L`, `SLF1_R`, `SLF2_L`, `SLF2_R`, `SLF3_L`, `SLF3_R`, `STR_L`, `STR_R`, `UF_L`, `UF_R`, `VOF_L`, `VOF_R`

### HCP1065

87 tracts from 1065 HCP subjects, with cerebellar tracts and cranial nerves. [Yeh, 2022](https://doi.org/10.1038/s41467-022-32595-4)

<figure class="yab-one" markdown="span">
![HCP1065, numbered](assets/resources/tracts-hcp1065_small.webp){ loading=lazy }
<figcaption><code>atlas='hcp1065_small'</code>, 10% of each tract's streamlines</figcaption>
</figure>

```python
yab.plot_tracts(atlas='hcp1065_small', views=['superior', 'inferior'], style='toon',
                labels=True, label_style='numbers')
```

the other sizes:

<div class="yab-variants" markdown>

<figure markdown="span">
![HCP1065, hcp1065_tiny](assets/resources/s/tracts-hcp1065_tiny.webp){ loading=lazy .yab-zoom data-big="../tracts-hcp1065_tiny.webp" }
<figcaption><code>atlas='hcp1065_tiny'</code>, 5% of each tract's streamlines</figcaption>
</figure>

<figure markdown="span">
![HCP1065, hcp1065_medium](assets/resources/s/tracts-hcp1065_medium.webp){ loading=lazy .yab-zoom data-big="../tracts-hcp1065_medium.webp" }
<figcaption><code>atlas='hcp1065_medium'</code>, 25% of each tract's streamlines</figcaption>
</figure>

</div>

??? note "the 87 tract names (all sizes)"

    `AC`, `AF_L`, `AF_R`, `AR_L`, `AR_R`, `CBT_L`, `CBT_R`, `CB_L`, `CB_R`, `CC`, `CNIII_L`, `CNIII_R`, `CNII_L`, `CNII_R`, `CNVIII_L`, `CNVIII_R`, `CNVII_L`, `CNVII_R`, `CNV_L`, `CNV_R`, `CPT_F_L`, `CPT_F_R`, `CPT_O_L`, `CPT_O_R`, `CPT_P_L`, `CPT_P_R`, `CST_L`, `CST_R`, `CS_A_L`, `CS_A_R`, `CS_P_L`, `CS_P_R`, `CS_S_L`, `CS_S_R`, `C_FPH_L`, `C_FPH_R`, `C_FP_L`, `C_FP_R`, `C_PHP_L`, `C_PHP_R`, `C_PH_L`, `C_PH_R`, `C_PO_L`, `C_PO_R`, `DRTT_L`, `DRTT_R`, `EMC_L`, `EMC_R`, `FAT_L`, `FAT_R`, `F_L`, `F_R`, `ICP_L`, `ICP_R`, `IFOF_L`, `IFOF_R`, `ILF_L`, `ILF_R`, `MCP`, `ML_L`, `ML_R`, `MdLF_L`, `MdLF_R`, `OR_L`, `OR_R`, `PAT_L`, `PAT_R`, `RST_L`, `RST_R`, `SCP`, `SLF1_L`, `SLF1_R`, `SLF2_L`, `SLF2_R`, `SLF3_L`, `SLF3_R`, `TR_A_L`, `TR_A_R`, `TR_P_L`, `TR_P_R`, `TR_S_L`, `TR_S_R`, `UF_L`, `UF_R`, `V`, `VOF_L`, `VOF_R`

### BundleSeg

70 bundles with TractSeg's definitions; names like AF_left and CC_1. [St-Onge et al., 2023](https://arxiv.org/abs/2308.10958), [Rheault, 2024](https://doi.org/10.5281/zenodo.12806268), [Wasserthal et al., 2018](https://doi.org/10.1016/j.neuroimage.2018.07.070)

<figure class="yab-one" markdown="span">
![BundleSeg, numbered](assets/resources/tracts-bundleseg_small.webp){ loading=lazy }
<figcaption><code>atlas='bundleseg_small'</code>, up to 250 streamlines per tract</figcaption>
</figure>

```python
yab.plot_tracts(atlas='bundleseg_small', views=['superior', 'inferior'], style='toon',
                labels=True, label_style='numbers')
```

the other sizes:

<div class="yab-variants" markdown>

<figure markdown="span">
![BundleSeg, bundleseg_tiny](assets/resources/s/tracts-bundleseg_tiny.webp){ loading=lazy .yab-zoom data-big="../tracts-bundleseg_tiny.webp" }
<figcaption><code>atlas='bundleseg_tiny'</code>, up to 100 streamlines per tract</figcaption>
</figure>

<figure markdown="span">
![BundleSeg, bundleseg_medium](assets/resources/s/tracts-bundleseg_medium.webp){ loading=lazy .yab-zoom data-big="../tracts-bundleseg_medium.webp" }
<figcaption><code>atlas='bundleseg_medium'</code>, up to 500 streamlines per tract</figcaption>
</figure>

<figure markdown="span">
![BundleSeg, bundleseg_large](assets/resources/s/tracts-bundleseg_large.webp){ loading=lazy .yab-zoom data-big="../tracts-bundleseg_large.webp" }
<figcaption><code>atlas='bundleseg_large'</code>, up to 1000 streamlines per tract</figcaption>
</figure>

</div>

??? note "the 70 tract names (all sizes)"

    `AF_left`, `AF_right`, `ATR_left`, `ATR_right`, `CC_1`, `CC_2`, `CC_3`, `CC_4`, `CC_5`, `CC_6`, `CC_7`, `CG_left`, `CG_right`, `CST_left`, `CST_right`, `FPT_left`, `FPT_right`, `FX_left`, `FX_right`, `ICP_left`, `ICP_right`, `IFO_left`, `IFO_right`, `ILF_left`, `ILF_right`, `MCP`, `MLF_left`, `MLF_right`, `OR_left`, `OR_right`, `POPT_left`, `POPT_right`, `SCP_left`, `SCP_right`, `SLF_III_left`, `SLF_III_right`, `SLF_II_left`, `SLF_II_right`, `SLF_I_left`, `SLF_I_right`, `STR_left`, `STR_right`, `ST_FO_left`, `ST_FO_right`, `ST_OCC_left`, `ST_OCC_right`, `ST_PAR_left`, `ST_PAR_right`, `ST_POSTC_left`, `ST_POSTC_right`, `ST_PREC_left`, `ST_PREC_right`, `ST_PREF_left`, `ST_PREF_right`, `ST_PREM_left`, `ST_PREM_right`, `T_OCC_left`, `T_OCC_right`, `T_PAR_left`, `T_PAR_right`, `T_POSTC_left`, `T_POSTC_right`, `T_PREC_left`, `T_PREC_right`, `T_PREF_left`, `T_PREF_right`, `T_PREM_left`, `T_PREM_right`, `UF_left`, `UF_right`

## brain meshes

these are the surfaces yabplot draws on: the cortex in `plot_cortical`, and the see-through
brain around the data in the other plots. pass the name to `bmesh=` (default `'midthickness'`), or
to `project_vol2surf` to sample a volume on that surface. for `plot_vertexwise`, give the files of
`get_surface_paths` to `load_vertexwise_mesh`. they are HCP group averages (fs_LR 32k, 32492
vertices per hemisphere) in MNI152NLin6Asym space ([Van Essen et al., 2013](https://doi.org/10.1016/j.neuroimage.2013.05.041), [Glasser et al., 2013](https://doi.org/10.1016/j.neuroimage.2013.04.127)).

each one also comes with the cerebellum and brainstem, under the same name with `_cb`. they are
only drawn: data still goes on the cortex. the cerebellum and brainstem are from FreeSurfer's aseg
and the Diedrichsen lobules ([Fischl et al., 2002](https://doi.org/10.1016/S0896-6273(02)00569-X), [Diedrichsen et al., 2009](https://doi.org/10.1016/j.neuroimage.2009.01.045)). `get_surface_paths` gives the cortex files only, also for a
`_cb` name; `load_bmesh` gives the whole mesh.

<div class="yab-variants" markdown>

<figure markdown="span">
![midthickness](assets/resources/s/bmesh-midthickness.webp){ loading=lazy }
<figcaption><code>midthickness</code>: halfway through the cortex (the default)</figcaption>
</figure>

<figure markdown="span">
![midthickness_cb](assets/resources/s/bmesh-midthickness_cb.webp){ loading=lazy }
<figcaption><code>midthickness_cb</code></figcaption>
</figure>

<figure markdown="span">
![pial](assets/resources/s/bmesh-pial.webp){ loading=lazy }
<figcaption><code>pial</code>: the outer surface of the cortex</figcaption>
</figure>

<figure markdown="span">
![pial_cb](assets/resources/s/bmesh-pial_cb.webp){ loading=lazy }
<figcaption><code>pial_cb</code></figcaption>
</figure>

<figure markdown="span">
![white](assets/resources/s/bmesh-white.webp){ loading=lazy }
<figcaption><code>white</code>: the inner surface, where white matter starts</figcaption>
</figure>

<figure markdown="span">
![white_cb](assets/resources/s/bmesh-white_cb.webp){ loading=lazy }
<figcaption><code>white_cb</code></figcaption>
</figure>

<figure markdown="span">
![swm](assets/resources/s/bmesh-swm.webp){ loading=lazy }
<figcaption><code>swm</code>: 1.5 mm under the white surface, in the superficial white matter</figcaption>
</figure>

<figure markdown="span">
![swm_cb](assets/resources/s/bmesh-swm_cb.webp){ loading=lazy }
<figcaption><code>swm_cb</code></figcaption>
</figure>

<figure markdown="span">
![inflated](assets/resources/s/bmesh-inflated.webp){ loading=lazy }
<figcaption><code>inflated</code>: smoothed, so the sulci show</figcaption>
</figure>

<figure markdown="span">
![inflated_cb](assets/resources/s/bmesh-inflated_cb.webp){ loading=lazy }
<figcaption><code>inflated_cb</code></figcaption>
</figure>

<figure markdown="span">
![very_inflated](assets/resources/s/bmesh-very_inflated.webp){ loading=lazy }
<figcaption><code>very_inflated</code>: smoothed further, almost round</figcaption>
</figure>

<figure markdown="span">
![very_inflated_cb](assets/resources/s/bmesh-very_inflated_cb.webp){ loading=lazy }
<figcaption><code>very_inflated_cb</code></figcaption>
</figure>

</div>

```python
# the left and right GIfTI files of the cortex
lh, rh = yab.data.get_surface_paths('pial', 'bmesh')
# the meshes as PyVista objects {'L': ..., 'R': ...}, with the cerebellum and brainstem
meshes = yab.mesh.load_bmesh('pial_cb')
# or draw on it
yab.plot_cortical(atlas='aparc', bmesh='pial')
```

## surface label

`nomedialwall` marks the cortex (1) and the medial wall (0) of the fs_LR 32k surfaces.
`project_vol2surf` uses it to leave the medial wall empty, and `build_cortical_atlas` to keep
regions off it ([Van Essen et al., 2012](https://doi.org/10.1093/cercor/bhr291), [Markello et al., 2022](https://doi.org/10.1038/s41592-022-01625-w)).

![the medial wall in dark grey](assets/resources/label-nomedialwall.webp){ loading=lazy .yab-half }

```python
lh, rh = yab.data.get_surface_paths('nomedialwall', 'label')  # GIfTI label files
```

## names and files

```python
yab.get_available_resources()                 # every name on this page, by category
yab.get_available_resources('subcortical')    # the names in one category
yab.get_atlas_regions('aseg', 'subcortical')  # the region names of an atlas, in order
yab.data.get_surface_paths('pial', 'bmesh')   # the left and right GIfTI files of a mesh
```

data given as a dict or a pandas Series is matched to the regions by these names; a list or an
array must follow their order ([data mapping](tutorials/data_mapping.ipynb)).
`get_surface_paths` takes `'bmesh'` or `'label'`.

## where downloads go

each resource is a zip in the [yabplot-data](https://github.com/teanijarv/yabplot-data) releases.
yabplot downloads it the first time you use it, checks it and unpacks it into a cache folder:

| system | folder |
|---|---|
| macOS | `~/Library/Caches/yabplot` |
| Linux | `~/.cache/yabplot` |
| Windows | `%LOCALAPPDATA%\yabplot\yabplot\Cache` |

`pooch.os_cache('yabplot')` gives the folder on your computer. all of it takes about 540 MB,
most of that tracts (`hcp1065_medium` alone 155 MB). you can delete the folder, or any resource
in it: yabplot downloads it again when it needs it. when a new yabplot version updates a resource,
the new one replaces it the next time you use it.

to work offline later, for example on a cluster without internet, download everything once:

```python
for category, names in yab.get_available_resources().items():
    for name in names:
        if category in ('bmesh', 'label'):
            yab.data.get_surface_paths(name, category)
        else:
            yab.get_atlas_regions(name, category)
```

the source, licence and papers of each one are in the
[licenses](https://github.com/teanijarv/yabplot-data/tree/main/licenses) folder of yabplot-data,
and in a `LICENSE.md` in most downloads. Brainnetome, MuSus-100 and XTRACT are for non-commercial
use only, and the Glasser atlas, XTRACT, HCP1065 and the brain meshes come under the
[HCP data use terms](https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).
