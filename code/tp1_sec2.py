#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP1 Section 2: Dématriçage (Demosaicking)

Ce script:
1. Charge les mosaïques TIFF normalisées et les métadonnées depuis ./images_intermediaires_sec1/
2. Applique le dématriçage par interpolation bilinéaire (À IMPLÉMENTER)
3. Applique le dématriçage Malvar-He-Cutler 2004 (À IMPLÉMENTER)
5. Génère des images de comparaison
6. Sauvegarde dans ./images_intermediaires_sec2/

Usage:
    python tp1_sec2.py --input-dir images_intermediaires_sec1 --output-dir images_intermediaires_sec2
"""

import numpy as np
import glob
import os
import time
from scipy.signal import convolve2d

from tp1_io import load_tiff, load_metadata, save_tiff16, save_jpeg, linear_to_srgb
from tp1_rapport import (
    html_document,
    section,
    subsection,
    figure,
    table,
    algorithm_box,
    save_report,
    create_demosaic_comparison_figure,
    create_difference_figure,
    find_edge_region,
    create_demosaic_zoom_figure,
)


# =============================================================================
# Fonctions Utilitaires
# =============================================================================


def get_color_masks(pattern_2x2, H, W):
    """
    Créer des masques booléens pour les canaux R, G, B selon le motif de Bayer.

    Args:
        pattern_2x2: Motif de Bayer 2x2 (ex: [['R','G'],['G','B']])
        H, W: Dimensions de l'image

    Returns:
        masks: Dict avec les masques booléens pour 'R', 'G', 'B'
        positions: Dict avec les positions (i,j) dans le motif 2x2 pour chaque couleur
    """
    positions = {"R": [], "G": [], "B": []}
    for i in range(2):
        for j in range(2):
            positions[pattern_2x2[i][j]].append((i, j))

    masks = {}
    for color in "RGB":
        mask = np.zeros((H, W), dtype=bool)
        for i, j in positions[color]:
            mask[i::2, j::2] = True
        masks[color] = mask

    return masks, positions


# =============================================================================
# Algorithmes de Dématriçage
# =============================================================================


def demosaic_bilinear(raw_data, pattern_2x2):
    """
    Dématriçage par interpolation bilinéaire.

    Approche simple: interpoler les valeurs de couleur manquantes
    en utilisant la moyenne des pixels voisins de la même couleur.

    Args:
        raw_data: Image mosaïque 2D normalisée [0, 1]
        pattern_2x2: Motif de Bayer 2x2 (ex: [['R','G'],['G','B']])

    Returns:
        Image RGB 3D [H, W, 3] normalisée [0, 1]
    """
    H, W = raw_data.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    masks, _ = get_color_masks(pattern_2x2, H, W)

    R_mask = masks['R']
    G_mask = masks['G']
    B_mask = masks['B']

    kernel_rb = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]],
        dtype=np.float32
        ) / 4.0

    kernel_g = np.array([
        [0, 1, 0],
        [1, 4, 1],
        [0, 1, 0]],
        dtype=np.float32
    ) / 4.0

    # Reconstruction des valeurs rouges

    R_known = raw_data * R_mask

    R_interp = convolve2d(
        R_known,
        kernel_rb,
        mode='same',
        boundary='symm'
    )

    R_norm = convolve2d(
        R_mask.astype(np.float32),
        kernel_rb,
        mode='same',
        boundary='symm'
    )

    rgb[..., 0] = np.where(R_norm > 0, R_interp / R_norm, 0)

    # Reconstruction des valeurs vertes

    G_known = raw_data * G_mask

    G_interp = convolve2d(
        G_known,
        kernel_g,
        mode='same',
        boundary='symm'
    )

    G_norm = convolve2d(
        G_mask.astype(np.float32),
        kernel_g,
        mode='same',
        boundary='symm'
    )

    rgb[..., 1] = np.where(G_norm > 0, G_interp / G_norm, 0)

    # Reconstruction des valeurs bleus

    B_known = raw_data * B_mask

    B_interp = convolve2d(
        B_known,
        kernel_rb,
        mode='same',
        boundary='symm'
    )

    B_norm = convolve2d(
        B_mask.astype(np.float32),
        kernel_rb,
        mode='same',
        boundary='symm'
    )

    rgb[..., 2] = np.where(B_norm > 0, B_interp / B_norm, 0)

    # `masks` est un dictionnaire avec les masques booléens pour 'R', 'G', 'B'
    # Indice: faites une convolution 2D avec les noyaux appropriés pour chaque canal.

    
    return np.clip(rgb, 0.0, 1.0)


def demosaic_malvar(raw_data, pattern_2x2):
    """
    Dématriçage Malvar-He-Cutler (version fidèle à l'article).

    Implémentation basée sur les kernels 5x5 exacts selon les positions.
    """

    H, W = raw_data.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)

    masks, positions = get_color_masks(pattern_2x2, H, W)
    Rm, Gm, Bm = masks['R'], masks['G'], masks['B']

    # Identifier les positions spécifiques des G
    G_positions = positions['G']
    R_positions = positions['R']
    B_positions = positions['B']

    # Créer des masques pour les deux types de G
    G_on_R_row = np.zeros((H, W), dtype=bool)  # G sur même ligne que R
    G_on_B_row = np.zeros((H, W), dtype=bool)  # G sur même ligne que B

    for g_i, g_j in G_positions:
        # Vérifier si G partage la ligne avec R ou B
        shares_row_with_R = any((g_i == r_i) for r_i, r_j in R_positions)
        shares_row_with_B = any((g_i == b_i) for b_i, b_j in B_positions)

        if shares_row_with_R:
            G_on_R_row[g_i::2, g_j::2] = True
        if shares_row_with_B:
            G_on_B_row[g_i::2, g_j::2] = True

    # Définition des kernels selon l'image

    # G at R locations ou G at B locations
    kernel_g_at_rb = np.array([
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, 4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0]
    ], dtype=np.float32) / 8.0

    # R at green in B row, R column (kernel en croix)
    # = G partage la ligne avec B, partage la colonne avec R
    kernel_rb_at_g_cross = np.array([
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, 4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0]
    ], dtype=np.float32) / 8.0

    # R at green in R row, B column (kernel aligné)
    # = G partage la ligne avec R, partage la colonne avec B
    kernel_rb_at_g_aligned = np.array([
        [0, 0, 0.5, 0, 0],
        [0, -1, 0, -1, 0],
        [-1, 4, 5, 4, -1],
        [0, -1, 0, -1, 0],
        [0, 0, 0.5, 0, 0]
    ], dtype=np.float32) / 8.0

    # R at blue locations (positions diagonales)
    kernel_rb_at_opposite = np.array([
        [0, 0, -1.5, 0, 0],
        [0, 2, 0, 2, 0],
        [-1.5, 0, 6, 0, -1.5],
        [0, 2, 0, 2, 0],
        [0, 0, -1.5, 0, 0]
    ], dtype=np.float32) / 8.0

    # ========== Reconstruction du canal Vert ==========
    G_interp = convolve2d(raw_data, kernel_g_at_rb, mode='same', boundary='symm')
    G = np.where(Gm, raw_data, G_interp)
    rgb[..., 1] = G

    # ========== Reconstruction du canal Rouge ==========
    R = np.zeros_like(raw_data)
    R[Rm] = raw_data[Rm]

    # R at G: distinguer les deux cas
    # Cas 1: G sur ligne B, colonne R (croix) -> utiliser kernel_cross
    R_at_G_cross = convolve2d(raw_data, kernel_rb_at_g_cross, mode='same', boundary='symm')

    # Cas 2: G sur ligne R, colonne B (aligné) -> utiliser kernel_aligned
    R_at_G_aligned = convolve2d(raw_data, kernel_rb_at_g_aligned, mode='same', boundary='symm')

    # Appliquer selon le type de position G
    R[G_on_B_row] = R_at_G_cross[G_on_B_row]  # G en ligne B = croix avec R
    R[G_on_R_row] = R_at_G_aligned[G_on_R_row]  # G en ligne R = aligné avec R

    # R at B: positions diagonales
    R_at_B = convolve2d(raw_data, kernel_rb_at_opposite, mode='same', boundary='symm')
    R[Bm] = R_at_B[Bm]

    rgb[..., 0] = R

    # ========== Reconstruction du canal Bleu ==========
    B = np.zeros_like(raw_data)
    B[Bm] = raw_data[Bm]

    # B at G: distinguer les deux cas (symétrique à R)
    # Cas 1: G sur ligne R, colonne B (croix) -> utiliser kernel_cross
    B_at_G_cross = convolve2d(raw_data, kernel_rb_at_g_cross, mode='same', boundary='symm')

    # Cas 2: G sur ligne B, colonne R (aligné) -> utiliser kernel_aligned
    B_at_G_aligned = convolve2d(raw_data, kernel_rb_at_g_aligned, mode='same', boundary='symm')

    # Appliquer selon le type de position G
    B[G_on_R_row] = B_at_G_cross[G_on_R_row]  # G en ligne R = croix avec B
    B[G_on_B_row] = B_at_G_aligned[G_on_B_row]  # G en ligne B = aligné avec B

    # B at R: positions diagonales
    B_at_R = convolve2d(raw_data, kernel_rb_at_opposite, mode='same', boundary='symm')
    B[Rm] = B_at_R[Rm]

    rgb[..., 2] = B

    return np.clip(rgb, 0.0, 1.0)


# =============================================================================
# Métriques de Qualité
# =============================================================================


def compute_psnr(img1, img2):
    """Calculer le PSNR entre deux images."""
    mse = np.mean((img1 - img2) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def compute_ssim(img1, img2):
    """
    Calculer le SSIM simplifié entre deux images.

    Note: Pour une implémentation complète, utilisez skimage.metrics.structural_similarity
    """
    from skimage.metrics import structural_similarity as ssim

    return ssim(img1, img2, data_range=1.0, channel_axis=2 if img1.ndim == 3 else None)


# =============================================================================
# Génération du Rapport HTML
# =============================================================================


def generate_report(results, output_dir):
    """Générer le rapport HTML pour la section 2."""
    # Section des algorithmes
    algorithms = algorithm_box(
        "A) Interpolation Bilinéaire",
        "<p>Moyenne des pixels voisins de la même couleur. Simple mais produit des artefacts aux contours.</p>",
    )
    algorithms += algorithm_box(
        "B) Malvar-He-Cutler (2004)",
        "<p>Interpolation corrigée par gradient. Réduit les artefacts de couleur aux contours. <strong>À IMPLÉMENTER</strong></p>",
    )
    algorithms += algorithm_box(
        "C) Dématriçage Appris",
        "<p>Modèle entraîné sur des fenêtres locales. Pour cycles supérieurs. <strong>À IMPLÉMENTER</strong></p>",
    )

    content = section("Algorithmes implémentés", algorithms, icon="📘")

    for result in results:
        basename = result["basename"]
        metrics = result.get("metrics", {})

        # Tableau des métriques
        rows = [
            [
                "Bilinéaire",
                f"{metrics.get('bilinear', {}).get('time', 0):.3f}",
                "-",
                "-",
            ],
        ]
        if "malvar" in metrics:
            rows.append(
                [
                    "Malvar-He-Cutler",
                    f"{metrics['malvar'].get('time', 0):.3f}",
                    f"{metrics['malvar'].get('psnr_vs_bilinear', 0):.2f}",
                    f"{metrics['malvar'].get('ssim_vs_bilinear', 0):.4f}",
                ]
            )

        section_content = subsection(
            "Comparaison côte à côte",
            figure(
                f"{basename}_comparison.png", "Comparaison des méthodes de dématriçage"
            ),
        )

        section_content += subsection(
            "Métriques de qualité",
            table(
                ["Méthode", "Temps (s)", "PSNR vs Bilinéaire", "SSIM vs Bilinéaire"],
                rows,
            ),
        )

        section_content += subsection(
            "Zoom sur les artefacts",
            figure(
                f"{basename}_zoom.png", "Recadrages montrant les artefacts de contour"
            ),
        )

        content += section(basename, section_content)

    html = html_document(
        "TP1 - Section 2",
        "Dématriçage (Demosaicing)",
        "🎨",
        content,
        accent_color="#778da9",
    )

    save_report(html, os.path.join(output_dir, "rapport_section2.html"))


# =============================================================================
# Traitement Principal
# =============================================================================


def process_mosaic_files(
    input_dir="images_intermediaires_sec1",
    output_dir="images_intermediaires_sec2",
    enable_malvar=True,
    enable_learned=False,
):
    """Traiter tous les fichiers TIFF mosaïques et appliquer le dématriçage."""
    os.makedirs(output_dir, exist_ok=True)

    tiff_files = [
        f
        for f in sorted(glob.glob(os.path.join(input_dir, "*.tiff")))
        if "zoom" not in f
    ]

    if not tiff_files:
        print(f"Aucun fichier TIFF trouvé dans {input_dir}/")
        return

    print(f"\n{'#'*60}")
    print("# Section 2: Dématriçage")
    print(f"{'#'*60}")
    print(f"\n{len(tiff_files)} fichier(s) TIFF trouvé(s)")

    results = []

    for tiff_path in tiff_files:
        basename = os.path.splitext(os.path.basename(tiff_path))[0]
        json_path = os.path.join(input_dir, f"{basename}.json")

        if not os.path.exists(json_path):
            print(f"  Ignoré {basename}: métadonnées non trouvées")
            continue

        print(f"\n{'='*60}")
        print(f"Traitement: {basename}")
        print("=" * 60)

        try:
            raw_data = load_tiff(tiff_path)
            metadata = load_metadata(json_path)
            pattern_2x2 = metadata["bayer_pattern_2x2"]

            result = {"basename": basename, "metrics": {}}

            # Bilinéaire (toujours exécuté)
            print("  [A] Dématriçage bilinéaire...")
            t0 = time.time()
            rgb_bilinear = demosaic_bilinear(raw_data, pattern_2x2)
            t_bilinear = time.time() - t0
            save_tiff16(
                rgb_bilinear, os.path.join(output_dir, f"{basename}_bilinear.tiff")
            )
            save_jpeg(
                rgb_bilinear, os.path.join(output_dir, f"{basename}_bilinear.jpg")
            )
            result["metrics"]["bilinear"] = {"time": t_bilinear}

            # Malvar-He-Cutler
            rgb_malvar = None
            if enable_malvar:
                print("  [B] Dématriçage Malvar-He-Cutler...")
                t0 = time.time()
                rgb_malvar = demosaic_malvar(raw_data, pattern_2x2)
                t_malvar = time.time() - t0
                save_tiff16(
                    rgb_malvar, os.path.join(output_dir, f"{basename}_malvar.tiff")
                )
                save_jpeg(
                    rgb_malvar, os.path.join(output_dir, f"{basename}_malvar.jpg")
                )
                result["metrics"]["malvar"] = {
                    "time": t_malvar,
                    "psnr_vs_bilinear": compute_psnr(rgb_malvar, rgb_bilinear),
                    "ssim_vs_bilinear": compute_ssim(rgb_malvar, rgb_bilinear),
                }

            # Figure de comparaison
            print("  Création des figures de comparaison...")
            images = {"Bilinéaire": rgb_bilinear}
            if rgb_malvar is not None:
                images["Malvar-He-Cutler"] = rgb_malvar

            create_demosaic_comparison_figure(
                images,
                os.path.join(output_dir, f"{basename}_comparison.png"),
                linear_to_srgb,
                title=f"Comparaison - {basename}",
            )

            # Figure de zoom
            edge_pos = find_edge_region(rgb_bilinear)
            center_pos = (rgb_bilinear.shape[0] // 2, rgb_bilinear.shape[1] // 2)
            create_demosaic_zoom_figure(
                images,
                edge_pos,
                center_pos,
                os.path.join(output_dir, f"{basename}_zoom.png"),
                linear_to_srgb,
                title=f"Zoom - {basename}",
            )

            results.append(result)

        except Exception as e:
            print(f"\nErreur lors du traitement de {tiff_path}: {e}")
            import traceback

            traceback.print_exc()

    if results:
        generate_report(results, output_dir)

    print(f"\n{'='*60}")
    print(f"Terminé! {len(results)} image(s) traitée(s) → {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TP1 Section 2: Dématriçage")
    parser.add_argument("--input-dir", "-i", default="images_intermediaires_sec1")
    parser.add_argument("--output-dir", "-o", default="images_intermediaires_sec2")
    parser.add_argument(
        "--no-malvar", action="store_true", help="Désactiver Malvar-He-Cutler"
    )
    parser.add_argument(
        "--learned",
        action="store_true",
        help="Activer le dématriçage appris (cycles supérieurs)",
    )

    args = parser.parse_args()
    process_mosaic_files(
        args.input_dir,
        args.output_dir,
        enable_malvar=not args.no_malvar,
        enable_learned=args.learned,
    )
