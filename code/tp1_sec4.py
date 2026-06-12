#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP1 Section 4: Mappage Tonal et Encodage d'Affichage

Ce script:
1. Charge les images XYZ depuis ./images_intermediaires_sec3/*_camera_xyz.tiff
2. Applique l'ajustement de luminosité (IMPLÉMENTÉ)
3. Applique le mappage tonal:
   - Linéaire (implémenté)
   - Reinhard (IMPLÉMENTÉ)
4. Convertit XYZ vers sRGB linéaire (implémenté)
5. Applique l'OETF sRGB (implémenté)
6. Sauvegarde le JPEG final en plusieurs qualités (IMPLÉMENTÉ)
7. Analyse les artefacts JPEG (IMPLÉMENTÉ)
8. Sauvegarde dans ./images_intermediaires_sec4/

Usage:
    python tp1_sec4.py --input-dir images_intermediaires_sec3 --output-dir images_intermediaires_sec4
"""

import numpy as np
import glob
import os
from PIL import Image

from tp1_io import (
    load_tiff,
    save_tiff16,
    linear_to_srgb,
    xyz_to_linear_srgb,
    quantize_to_8bit,
)
from tp1_rapport import (
    html_document,
    section,
    subsection,
    figure,
    table,
    algorithm_box,
    formula_box,
    save_report,
    comparison_grid,
    create_tonemapping_curves_figure,
    create_tonemapping_comparison_figure,
    create_oetf_comparison_figure,
    create_dynamic_range_figure,
    create_jpeg_quality_comparison_figure,
)


# =============================================================================
# Ajustement de Luminosité
# =============================================================================


def adjust_brightness(xyz_image, percentile=99):
    """
    Ajuster la luminosité de l'image en normalisant au percentile donné.

    Mesure le percentile spécifié du canal Y (luminance) et divise
    toute l'image par cette valeur pour normaliser la luminosité.

    Args:
        xyz_image: Image XYZ [H, W, 3]
        percentile: Percentile à utiliser pour la normalisation (défaut: 99)

    Returns:
        Image XYZ avec luminosité ajustée

    """
    Y = xyz_image[:, :, 1]

    valid_Y = Y[Y > 0]

    if valid_Y.size == 0:
        print("Warning: No valid luminance values, skipping brightness adjustment")
        return xyz_image.copy()

    percentile_value = np.percentile(valid_Y, percentile)

    if percentile_value <= 0:
        print("Warning: Percentile value <= 0, skipping brightness adjustment")
        return xyz_image.copy()

    adjusted = xyz_image / percentile_value

    print(f"    Brightness adjustment: divided by {percentile_value:.6f} "
          f"({percentile}th percentile of Y)")

    return adjusted


# =============================================================================
# Opérateurs de Mappage Tonal
# =============================================================================


def tonemap_linear(xyz_image):
    """
    Mappage tonal linéaire (identité) - pas de compression.

    Les valeurs > 1 seront clippées lors de la conversion finale.

    Args:
        xyz_image: Image XYZ [H, W, 3]

    Returns:
        Image XYZ (copie)
    """
    return xyz_image.copy()


def tonemap_reinhard(xyz_image):
    """
    Mappage tonal de Reinhard (2002).

    La compression dynamique est appliquée sur la luminance Y :
        Y_out = Y / (1 + Y)

    Les canaux X et Z sont ensuite mis à l'échelle afin de préserver
    la chromaticité de l'image.
    """

    Y = xyz_image[:, :, 1]

    Y_mapped = Y / (1.0 + Y)

    eps = 1e-6
    scale = Y_mapped / np.maximum(Y, eps)

    mapped = np.empty_like(xyz_image)

    mapped[:, :, 0] = xyz_image[:, :, 0] * scale  # X
    mapped[:, :, 1] = Y_mapped  # Y
    mapped[:, :, 2] = xyz_image[:, :, 2] * scale  # Z

    return mapped


# =============================================================================
# Sauvegarde d'Images
# =============================================================================


def save_jpeg_multiple_qualities(img_8bit, basename, output_dir, qualities=[95, 75, 50, 25]):
    """
    Sauvegarder une image en JPEG avec plusieurs qualités.

    Args:
        img_8bit: Image uint8 [H, W, 3]
        basename: Nom de base pour les fichiers
        output_dir: Répertoire de sortie
        qualities: Liste des qualités JPEG à sauvegarder

    Returns:
        Dict {quality: (filepath, filesize_kb)}
    """
    results = {}

    for quality in qualities:
        filepath = os.path.join(output_dir, f"{basename}_quality{quality}.jpg")
        Image.fromarray(img_8bit, mode="RGB").save(filepath, "JPEG", quality=quality)

        # Obtenir la taille du fichier en KB
        filesize_kb = os.path.getsize(filepath) / 1024
        results[quality] = (filepath, filesize_kb)

        print(f"  Saved JPEG Q{quality}: {filepath} ({filesize_kb:.1f} KB)")

    return results


def save_jpeg(img_8bit, filepath, quality=95):
    """
    Sauvegarder une image en JPEG.

    Args:
        img_8bit: Image uint8 [H, W, 3]
        filepath: Chemin de sortie
        quality: Qualité JPEG (1-100, défaut: 95)
    """
    Image.fromarray(img_8bit, mode="RGB").save(filepath, "JPEG", quality=quality)
    print(f"  Saved JPEG: {filepath}")


def save_png(img_8bit, filepath):
    """
    Sauvegarder une image en PNG (sans perte).

    Args:
        img_8bit: Image uint8 [H, W, 3]
        filepath: Chemin de sortie
    """
    Image.fromarray(img_8bit, mode="RGB").save(filepath, "PNG")
    filesize_kb = os.path.getsize(filepath) / 1024
    print(f"  Saved PNG: {filepath} ({filesize_kb:.1f} KB)")
    return filesize_kb


# =============================================================================
# Analyse de Plage Dynamique
# =============================================================================


def analyze_dynamic_range(image_linear):
    """Analyser l'écrêtage des hautes lumières et l'écrasement des ombres."""
    lum = (
            0.2126 * image_linear[:, :, 0]
            + 0.7152 * image_linear[:, :, 1]
            + 0.0722 * image_linear[:, :, 2]
    )

    highlight_pct = np.sum(lum >= 0.99) / lum.size * 100
    shadow_pct = np.sum(lum <= 0.01) / lum.size * 100

    valid = lum[lum > 0]
    if len(valid) > 0:
        min_lum, max_lum = np.percentile(valid, 1), np.percentile(valid, 99)
        dr_stops = np.log2(max_lum / min_lum) if min_lum > 0 else 0
    else:
        dr_stops = 0

    return {
        "highlight_clipped_percent": highlight_pct,
        "shadow_crushed_percent": shadow_pct,
        "dynamic_range_stops": dr_stops,
        "min_luminance": float(np.min(lum)),
        "max_luminance": float(np.max(lum)),
        "mean_luminance": float(np.mean(lum)),
    }


# =============================================================================
# Génération du Rapport HTML
# =============================================================================


def generate_report(results, output_dir):
    """
    Générer un rapport HTML template pour toutes les sections du TP1.

    Crée un rapport complet avec:
    - Section 1: Chargement et compréhension des données RAW
    - Section 2: Dématriçage (Demosaicking)
    - Section 3: Balance des Blancs (White Balance)
    - Section 4: Mappage tonal et encodage d'affichage

    Inclut toutes les figures générées et des espaces "À remplir" pour l'étudiant.
    """
    # Définir les répertoires de sortie pour chaque section
    # Si output_dir est "images_intermediaires_sec4", base_dir sera le répertoire parent
    if "images_intermediaires_sec" in os.path.basename(output_dir):
        base_dir = os.path.dirname(output_dir) or "."
    else:
        base_dir = output_dir

    sec1_dir = os.path.join(base_dir, "images_intermediaires_sec1")
    sec2_dir = os.path.join(base_dir, "images_intermediaires_sec2")
    sec3_dir = os.path.join(base_dir, "images_intermediaires_sec3")
    sec4_dir = output_dir

    # Images spécifiques pour les sections 1-3
    report_basenames = ["a0018-kme_234", "a0387-IMG_3388"]

    # Obtenir la liste des basenames (noms de fichiers sans extension)
    basenames = [result["basename"] for result in results] if results else []

    # Si aucun résultat, chercher les fichiers dans les répertoires
    if not basenames:
        # Chercher dans sec1
        tiff_files = glob.glob(os.path.join(sec1_dir, "*.tiff"))
        basenames = [os.path.splitext(os.path.basename(f))[0] for f in tiff_files if "zoom" not in f]
        basenames = list(set(basenames))  # Dédupliquer

    content = ""

    # =============================================================================
    # SECTION 1: Chargement et Compréhension des Données RAW
    # =============================================================================
    sec1_content = ""

    # Texte d'introduction pour la section 1
    sec1_content += subsection(
        "Introduction",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #4fc3f7;">'
        '<p style="color: #a0a0a0; font-style: italic;">Une image RAW contient les données brutes du capteur de l\'appareil avant tout traitement logiciel. '
        'Le format RAW est une matrice 2D dont dans laquelle chaque element est un pixel contenant la valeur numérique de l\'intensité lumineuse. '
        'Le motif de bayer est un filtre de couleur placé devant le capteur afin de capturer l\'information de couleur. Chaque pixel du est recouvert d\'un '
        'filtre rouge, vert ou bleu et le motif contient deux fois plus de vert que de rouges ou bleu. Enfin, Les valeurs RAW dépendent du capteur, de sa profondeur '
        'en bits et de son niveau noir. Elles sont donc normalisées afin d\'être ramenées dans un intervalle standard entre 0 et 1, ce qui permet d\'effectuer des '
        'opérations de traitement d\'image de manière cohérente et indépendante du matériel. </p>'

        '</div>'
    )

    for basename in report_basenames:
        sec1_img_content = ""

        # Figure: Zoom sur la mosaïque Bayer
        zoom_path = os.path.join(sec1_dir, f"{basename}_zoom16x16.png")
        if os.path.exists(zoom_path):
            sec1_img_content += subsection(
                f"Région 16×16 de la mosaïque - {basename}",
                figure(f"../images_intermediaires_sec1/{basename}_zoom16x16.png",
                       "Zoom sur une région 16×16 montrant les valeurs normalisées et le motif de Bayer coloré.")
            )

        if sec1_img_content:
            sec1_content += section(f"Image: {basename}", sec1_img_content)

    # Analyse et observations
    sec1_content += subsection(
        "Analyse et observations",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #4fc3f7;">'
        '<p style="color: #a0a0a0; font-style: italic;">Dans les deux exemples, on peut bien visualisé la nature des données RAW. '
        'Dans les images de gauche, on peut voir que chaque pixel ne correspond qu\'à une intensité de lumiere. Dans les images de droite, on peut bien voir '
        'les motifs de bayer (BGGR et RGGB) où chaque pixel est coloré. On peut aussi remarqué qu\'il y a deux plus de vert que les autres couleurs.  </p>'
        '</div>'
    )

    content += section("Section 1: Chargement et Compréhension des Données RAW", sec1_content, icon="📷")

    # =============================================================================
    # SECTION 2: Dématriçage (Demosaicking)
    # =============================================================================
    sec2_content = ""

    # Texte d'introduction pour la section 2
    sec2_content += subsection(
        "Introduction",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #778da9;">'
        '<p style="color: #a0a0a0; font-style: italic;">Le dématriçage permet de reconstruire une image RGB à partir de l\'image RAW issue d\'un '
        'capteur à motif de Bayer. Le but est de reconstruire les informations des deux autres couleurs sur chaque pixel à partir des pixels voisins. '
        'Deux méthodes ont été implémenté, la méthode bilinéaire et la méthode Malvar-He-Cutler. La méthode bilinéaire utilise la moyenne des pixels voisins afin d\'estimer '
        'les valeurs manquantes. Par exemple, un pixel vert utilisera la moyenne des pixels rouges pour trouver la valeur rouge manquantes et meme chose pour la valeur bleu. '
        'La méthode Malvar–He–Cutler est une version améliorée de la methode bilinéaire dans lequel on ajoute des corrections aux couleurs. On effectue des corrections directionelles '
        'sur lors de la reconstruction du vert. Puis, on corrige les rouge et les bleu via le canal vert. La méthode de Malvar–He–Cutler devrais en theorie réduire les probleme du bilinéaire '
        'comme le mélange de couleurs sur le contours et une mauvaise reconstruction des détails fins.  </p>'


        '</div>'
    )

    for basename in report_basenames:
        sec2_img_content = ""

        # Figure: Comparaison des méthodes
        comp_path = os.path.join(sec2_dir, f"{basename}_comparison.png")
        if os.path.exists(comp_path):
            sec2_img_content += subsection(
                f"Comparaison des méthodes - {basename}",
                figure(f"../images_intermediaires_sec2/{basename}_comparison.png",
                       "Comparaison des méthodes de dématriçage")
            )

        # Figure: Zoom sur les artefacts
        zoom_path = os.path.join(sec2_dir, f"{basename}_zoom.png")
        if os.path.exists(zoom_path):
            sec2_img_content += subsection(
                f"Zoom sur les artefacts - {basename}",
                figure(f"../images_intermediaires_sec2/{basename}_zoom.png",
                       "Recadrages montrant les artefacts de contour")
            )

        if sec2_img_content:
            sec2_content += section(f"Image: {basename}", sec2_img_content)

    # Analyse et observations
    sec2_content += subsection(
        "Analyse et observations",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #778da9;">'
        '<p style="color: #a0a0a0; font-style: italic;">La méthode bilinéaire à un temps moyen de 0,815 secondes alors que la méthode Malvar-He-Cutler '
        'à un temps moyen de 1,802 secondes. La méthode Malvar-He-Cutler est donc moins efficace d\'en moyenne 1 seconde ce qui n\'est pas problématique en pratique. De plus, '
        'Le PSNR entre les deux methodes est en moyenne de 38.05 et le SSIM moyen est de 0.9036. Les deux methodes ont donnes des resultats assez similaire mais on peut tout de meme '
        'remarquer des differences. Par exemple, on peut remarquer une perte de details avec la methode du bilineaire surout dans la photo du canyon. En effet, les images de la methode '
        'Malvar-He-Cutler sont moins flou que ceux du bilineaire.</p>'
        '</div>'
    )

    content += section("Section 2: Dématriçage (Demosaicking)", sec2_content, icon="🎨")

    # =============================================================================
    # SECTION 3: Balance des Blancs (White Balance)
    # =============================================================================
    sec3_content = ""

    # Texte d'introduction pour la section 3
    sec3_content += subsection(
        "Introduction",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #e94560;">'
        '<p style="color: #a0a0a0; font-style: italic;">La balance des blancs permet de représenter correctement les couleurs, peu importe l\'éclairage. '
        'Elle consiste à neutraliser la dominante de couleur de la lumière ambiante. Trois méthode ont été utilisées, région neutre, Grey World et celle de la caméra. '
        ''
        'La méthode de la région neutre parcours l\'image afin de trouver la zone la plus neutre possible. C\'est à dire, là où R = G = B. Ensuite, on utilise cette région pour '
        'appliquer une correction des couleurs sur l\'image entière. Cette méthode est facile à implémenter et rapide mais dépend d\'une zone neutre qui peut être fausse '
        'ce qui peut fausser tout. '
        ''
        'La méthode du grey world a comme hypothèse que la moyenne la couleur moyenne d\'une image est grise. Cette méthode calcule donc lla moyenne des RGB afin '
        'encore une fois d\'appliquer une correction des coulerus sur l\'image entière. Cette méthode est aussi facile à implémenter et peut fonctionner sans objet blanc '
        'mais peut être fausser si une couleur est omniprésente dans une image. '
        ''
        'La méthode de la caméra utilise l\'algorithem de balance des blancs déjà donner par la caméra. Cette méthode donnera un résultat visuellement très bons mais son algorithme n\'est souvent pas '
        'documenté et non reproductible entre marque.  '
        '</p>'
        '</div>'
    )

    for basename in report_basenames:
        sec3_img_content = ""

        # Figure: Comparaison des méthodes
        comp_path = os.path.join(sec3_dir, f"{basename}_comparison.png")
        if os.path.exists(comp_path):
            sec3_img_content += subsection(
                f"Comparaison des méthodes - {basename}",
                figure(f"../images_intermediaires_sec3/{basename}_comparison.png",
                       "Comparaison des méthodes de balance des blancs")
            )

        # Figure: Conversion XYZ
        xyz_path = os.path.join(sec3_dir, f"{basename}_xyz_comparison.png")
        if os.path.exists(xyz_path):
            sec3_img_content += subsection(
                f"Conversion XYZ - {basename}",
                figure(f"../images_intermediaires_sec3/{basename}_xyz_comparison.png",
                       "Images converties en XYZ puis reconverties en sRGB")
            )

        if sec3_img_content:
            sec3_content += section(f"Image: {basename}", sec3_img_content)

    # Analyse et observations
    sec3_content += subsection(
        "Analyse et observations",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #e94560;">'
        '<p style="color: #a0a0a0; font-style: italic;">Les trois méthodes ont donné des résultats similaires sur certaines images mais largement différents sur d\'autres. '
        'Par exemple, l\'image du canyon a des resultats similiraire mais celui de l\'abeille a des résulats largement différent. Comme l\'image de l\'abeille n\'a pas beaucoup de blanc, '
        'la méthode de région neutre n\'a pas trouvé de zone neutre et donc la balance ne s\'est pas bien effectué. Pour le grey world, comme l\'image contient beaucoup de jaune, la moyenne '
        'des couleurs est plus proche du rouge que du gris, donc l\'algorithme à suraugmenter les bleus, ce qui explique pourquoi l\'abeille est bleuté. '
        ''
        'La conversion vers l\'espace XYZ permet de standardiser l\'image RBG de la caméra dont l\'espace colorimétrique propre au capteur vers un espace standardisé ind.pendant du dispositif.  '
        ''
        '</p>'
        '</div>'
    )

    content += section("Section 3: Balance des Blancs (White Balance)", sec3_content, icon="⚪")

    # =============================================================================
    # SECTION 4: Mappage Tonal et Encodage d'Affichage
    # =============================================================================
    sec4_content = ""

    # Texte d'introduction pour la section 4
    sec4_content += subsection(
        "Introduction",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #778da9;">'
        '<p style="color: #a0a0a0; font-style: italic;">Les images RAW ont une plage dynamique de luminance trop large pour être afficher correctement sur '
        'un dispositif. Le mappage tonal permet de régler ce problème en compressant les fortes luminances et d\'amplifier les faibles '
        'afin de produire une image affichable tout en préservant les détails visuels. On utilise les opérateur globaux comme linéaire et Reinhard. '
        ''
        'L\'opérateur linéaire ne compresse rien. Très simple, mais sature les hautes lumière. '
        'L\'opérateur de reinhard compresse les hautes lumières tout en préservant les détails dans les ombres en utilisant la formule suivante: Y_out = Y / (1 + Y) '
        ''
        'Ensuite, on utilise l\'opérateur OETF sRGB pour transformer l\'image d\'un espace linéaire dans un espace sRBG pour afin d\'adapter l\'image à l\'affichage'
        '</p>'
        '</div>'
    )

    # Concepts et algorithmes
    algorithms = algorithm_box(
        "A) Ajustement de luminosité",
        "<p>Division par le 99e percentile. <strong>IMPLÉMENTÉ</strong></p>",
    )
    algorithms += algorithm_box(
        "B) Mappage tonal",
        "<p><b>Linéaire:</b> Pas de compression.</p>"
        "<p><b>Reinhard:</b> <code>L_out = L_in / (1 + L_in)</code>. <strong>IMPLÉMENTÉ</strong></p>",
    )
    algorithms += algorithm_box(
        "C) Conversion XYZ → sRGB",
        "<p>Matrice standard D65 suivie de l'OETF sRGB. <strong>IMPLÉMENTÉ</strong></p>",
    )
    algorithms += algorithm_box(
        "D) OETF sRGB",
        formula_box("sRGB = 1.055 × linéaire^(1/2.4) − 0.055")
        + "<p><strong>IMPLÉMENTÉ</strong></p>",
    )
    algorithms += algorithm_box(
        "E) Analyse des artefacts JPEG",
        "<p>Sauvegarde en différentes qualités (95, 75, 50, 25) et analyse des artefacts. <strong>IMPLÉMENTÉ</strong></p>",
    )

    sec4_content += subsection("Concepts et algorithmes", algorithms)

    # Figure: Courbes de mappage tonal
    curves_path = os.path.join(sec4_dir, "tonemapping_curves.png")
    if os.path.exists(curves_path):
        sec4_content += subsection(
            "Courbes de mappage tonal",
            figure("tonemapping_curves.png", "Comparaison des courbes de réponse")
        )

    # Figures pour chaque image
    # Utiliser results si disponible, sinon utiliser basenames
    if results:
        images_to_process = [r for r in results]
    else:
        images_to_process = [{"basename": bn} for bn in basenames]

    for result in images_to_process:
        basename = result["basename"]
        dr = result.get("dynamic_range", {})
        jpeg_analysis = result.get("jpeg_analysis", {})

        sec4_img_content = ""

        # Figure: Comparaison des opérateurs
        comp_path = os.path.join(sec4_dir, f"{basename}_tonemapping_comparison.png")
        if os.path.exists(comp_path):
            sec4_img_content += subsection(
                "Comparaison des opérateurs",
                figure(
                    f"{basename}_tonemapping_comparison.png",
                    "Comparaison: Linéaire, Reinhard",
                ),
            )

        # Figure: Avant/Après OETF
        oetf_path = os.path.join(sec4_dir, f"{basename}_oetf_comparison.png")
        if os.path.exists(oetf_path):
            sec4_img_content += subsection(
                "Avant/Après OETF",
                figure(
                    f"{basename}_oetf_comparison.png",
                    "L'OETF encode les valeurs linéaires pour l'affichage",
                ),
            )

        # Figure: Comparaison qualités JPEG
        jpeg_comp_path = os.path.join(sec4_dir, f"{basename}_jpeg_quality_comparison.png")
        if os.path.exists(jpeg_comp_path):
            # Tableau des tailles de fichiers
            jpeg_table = ""
            if jpeg_analysis:
                rows = []
                # D'abord PNG
                if 'png' in jpeg_analysis:
                    rows.append(["PNG (sans perte)", f"{jpeg_analysis['png']:.1f} KB", "—"])

                # Ensuite les qualités JPEG triées
                jpeg_qualities = [q for q in jpeg_analysis.keys() if q != 'png']
                for quality in sorted(jpeg_qualities, reverse=True):
                    filesize = jpeg_analysis[quality]
                    compression_ratio = jpeg_analysis.get('png', filesize) / filesize if 'png' in jpeg_analysis else 1.0
                    rows.append([f"Qualité {quality}", f"{filesize:.1f} KB", f"{compression_ratio:.1f}×"])

                jpeg_table = table(
                    ["Format", "Taille fichier", "Ratio vs PNG"],
                    rows
                )

            sec4_img_content += subsection(
                "Analyse JPEG: Qualité vs Taille",
                figure(
                    f"{basename}_jpeg_quality_comparison.png",
                    "Comparaison visuelle des différentes qualités JPEG (95, 75, 50, 25) et PNG"
                ) + jpeg_table
            )

        # Figure: Image finale
        final_path_reinhard = os.path.join(sec4_dir, f"{basename}_final_reinhard.jpg")
        final_path_linear = os.path.join(sec4_dir, f"{basename}_final_linear.jpg")

        if os.path.exists(final_path_reinhard) and os.path.exists(final_path_linear):
            sec4_img_content += subsection(
                "Images finales",
                '<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;">' +
                figure(f"{basename}_final_reinhard.jpg", "Image JPEG finale - Reinhard (qualité 95)") +
                figure(f"{basename}_final_linear.jpg", "Image JPEG finale - Linéaire (qualité 95)") +
                '</div>'
            )
        elif os.path.exists(final_path_reinhard):
            sec4_img_content += subsection(
                "Image finale",
                figure(f"{basename}_final_reinhard.jpg", "Image JPEG finale - Reinhard (qualité 95)"),
            )
        elif os.path.exists(final_path_linear):
            sec4_img_content += subsection(
                "Image finale",
                figure(f"{basename}_final_linear.jpg", "Image JPEG finale - Linéaire (qualité 95)"),
            )

        # Figure: Plage dynamique
        dr_path = os.path.join(sec4_dir, f"{basename}_dynamic_range.png")
        if os.path.exists(dr_path):
            dr_table = ""
            if dr:
                dr_table = table(
                    ["Métrique", "Valeur"],
                    [
                        [
                            "Plage dynamique",
                            f"{dr.get('dynamic_range_stops', 0):.1f} stops",
                        ],
                        [
                            "Hautes lumières écrêtées",
                            f"{dr.get('highlight_clipped_percent', 0):.2f}%",
                        ],
                        ["Ombres écrasées", f"{dr.get('shadow_crushed_percent', 0):.2f}%"],
                    ],
                )
            sec4_img_content += subsection(
                "Plage dynamique",
                figure(
                    f"{basename}_dynamic_range.png", "Analyse des hautes lumières et ombres"
                ) + dr_table,
            )

        if sec4_img_content:
            sec4_content += section(basename, sec4_img_content)

    # Analyse et observations
    sec4_content += subsection(
        "Analyse et observations",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #778da9;">'
        '<p style="color: #a0a0a0; font-style: italic;">''On peut remarqué que les images du linéaire sont plus saturé que ceux de reinhard. C\'est très notable dans '
        'l\'image du canyon où le ciel et la partie éclairé du canyon ont un intensité plus élevé que dans l\'image de reinhard Cette différence est moins visible '
        'dans les images plus sombre comme celle du gorille où il n\' a pas beaucoup de différence notable. On peut aussi voir l\'impact de l\'OETF sur l\'apparence'
        'de l\'image. On peut voir qu\'avant l\'OETF les couleurs de l\'image sont très distorsionné. Ceci est très visible dans l\'image du tunnel et de l\'abeille dans'
        'lesquelles les images ont un comme un filtre rouge par dessus. Ensuite, la plage dynamique moyenne des images est de 4,1 stops ce qui signifie que le pixel le plus claire'
        'est en moyenne 17 fois plus lumineux que celui le plus sombre. Toutes les images tournent autour de 0% pour les hautes lumières écrêtées et environ 1% pour les ombres écrasées'
        'Une seul image sort de l\'ordinaire c\'est celle de mon image personnel 1 (imagePerso1) qui a des ombres écrasées à une valeur de 32%. Enfin, les il n\'y a pas beaucoup de difference'
        'entre les artefacts JPEG à différentes qualités sauf encore pour imagePerso1 dans laquelle la qualité à 25 fait apparaitre des artefacts sur le mur.'
        ''
        'À remplir: Comparez les résultats des différents opérateurs de mappage tonal. '
        'Discutez de l\'impact de l\'OETF sur l\'apparence de l\'image. Analysez la plage dynamique et les zones écrêtées/écrasées. '
        'Discutez des artefacts JPEG à différentes qualités.</p>'
        '</div>'
    )

    content += section("Section 4: Mappage Tonal et Encodage d'Affichage", sec4_content, icon="🎨")

    # =============================================================================
    # GRILLE DE COMPARAISON DES IMAGES FINALES
    # =============================================================================
    # Collecter toutes les images finales JPG de la section 4 et leurs références
    comparisons = []
    # Utiliser les images Reinhard pour les comparaisons
    jpg_files = sorted(glob.glob(os.path.join(sec4_dir, "*_final_reinhard.jpg")))

    for jpg_path in jpg_files:
        basename = os.path.basename(jpg_path).replace("_final_reinhard.jpg", "")
        final_src = os.path.basename(jpg_path)

        # Chercher l'image de référence correspondante
        reference_src = None
        srgb_path = os.path.join(sec1_dir, f"{basename}_srgb.jpg")
        if os.path.exists(srgb_path):
            reference_src = f"../images_intermediaires_sec1/{basename}_srgb.jpg"

        if reference_src:
            comparisons.append({
                "basename": basename,
                "final_src": final_src,
                "reference_src": reference_src,
                "final_alt": f"Image finale Reinhard - {basename}",
                "reference_alt": f"Référence sRGB - {basename}"
            })
        else:
            # Si pas de référence, ajouter quand même l'image finale seule
            comparisons.append({
                "basename": basename,
                "final_src": final_src,
                "reference_src": final_src,  # Dupliquer pour l'affichage
                "final_alt": f"Image finale Reinhard - {basename}",
                "reference_alt": f"Image finale Reinhard - {basename}"
            })

    if comparisons:
        grid_content = subsection(
            "Comparaison: Vos résultats vs Références sRGB",
            '<p style="color: #a0a0a0; margin-bottom: 20px;">Comparez vos images finales avec les aperçus sRGB générés par rawpy. Cliquez sur une image pour l\'agrandir.</p>'
        )
        grid_content += comparison_grid(comparisons)
        content += section("Comparaison des Images Finales", grid_content, icon="🖼️")

    # =============================================================================
    # CONCLUSION GÉNÉRALE
    # =============================================================================
    conclusion_content = subsection(
        "Conclusion",
        '<div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #ffd54f;">'
        '<p style="color: #a0a0a0; font-style: italic;">'
        'En résumer, Une image RAW contient les données brutes et linéaires du capteur, où chaque pixel ne mesure qu’une seule couleur selon la matrice de Bayer. '
        'Elle offre une grande plage dynamique, mais n’est pas directement affichable. Le dématriçage permet alors de reconstruire une image RGB complète en interpolant '
        'les composantes manquantes de chaque pixel. Ensuite, la balance des blancs ajuste les canaux rouge, vert et bleu afin de compenser la couleur de l’éclairage et '
        'd’obtenir des couleurs neutres et cohérentes. Enfin, le mappage tonal et la correction gamma compressent la dynamique de l’image pour l’adapter à l’affichage, '
        'avant l’enregistrement dans un format standard comme le JPEG ou le PNG. Le plus grand défi rencontré était probablement lors du dématriçage, j\'ai eu de la'
        'difficulté à comprendre comment on devrais utilisé les matrices pour effectué les opérations bilinéaire et Malvar-He-Cutler sur les pixels. Cependant, j\'ai tout de même '
        'beaucoup appris sur comment les caméras modifient les images qu\'elles capture afin que les humains puisse mieux les reconnaitres. J\'ai aussi appris comment effectuer des'
        'opérations sur les pixels. Une amélioration que j\'aurais pu faire est la réduction du bruit après le dématriçage, de plus jèaurais aimé prendre plus de photo et de pouvoir rajouter '
        'une section appart dans mon rapport qui discute uniquement de mes images personnelles. '
        ''
        'Enfin, on peut voir commme résulat final que les images finales sont plus décoloré que ceux de référence. On dirait qu\'il y a un filtre jaunatre sur les finales comparées'
        'au référence.'
        ''
        'À remplir: Faites une synthèse de votre travail sur les quatre sections. '
        'Discutez des défis rencontrés, des apprentissages, et des améliorations possibles. '
        'Comparez vos résultats avec les images de référence.</p>'
        '</div>'
    )

    content += section("Conclusion", conclusion_content, icon="📝")

    # Générer le document HTML final
    html = html_document(
        "Rapport TP1 - &lt;Philippe Lebel&gt;",
        "",
        "📸",
        content,
        accent_color="#778da9",
    )

    save_report(html, os.path.join(output_dir, "rapport_complet.html"))


# =============================================================================
# Traitement Principal
# =============================================================================


def process_display_encoding(
        input_dir="images_intermediaires_sec3",
        output_dir="images_intermediaires_sec4",
        input_suffix="_camera_xyz.tiff",
):
    """Traiter les images XYZ avec mappage tonal et encodage d'affichage."""
    os.makedirs(output_dir, exist_ok=True)

    tiff_files = sorted(glob.glob(os.path.join(input_dir, f"*{input_suffix}")))

    if not tiff_files:
        print(f"Aucun fichier *{input_suffix} trouvé dans {input_dir}/")
        return

    print(f"\n{'#' * 60}")
    print("# Section 4: Mappage Tonal et Encodage d'Affichage")
    print(f"{'#' * 60}")
    print(f"\n{len(tiff_files)} fichier(s) trouvé(s)")

    # Générer la figure des courbes une seule fois
    create_tonemapping_curves_figure(os.path.join(output_dir, "tonemapping_curves.png"))

    results = []

    for tiff_path in tiff_files:
        basename = os.path.basename(tiff_path).replace(input_suffix, "")

        print(f"\n{'=' * 60}")
        print(f"Traitement: {basename}")
        print("=" * 60)

        try:
            xyz_image = load_tiff(tiff_path)
            result = {"basename": basename}

            # Ajustement de luminosité
            print("  [0] Ajustement de luminosité...")
            xyz_image = adjust_brightness(xyz_image, percentile=99)

            # Comparaison des opérateurs de mappage tonal
            print("  [A] Comparaison du mappage tonal...")
            tonemap_funcs = {
                "Linéaire": tonemap_linear,
                "Reinhard": tonemap_reinhard,
            }
            srgb_results = create_tonemapping_comparison_figure(
                xyz_image,
                os.path.join(output_dir, f"{basename}_tonemapping_comparison.png"),
                tonemap_funcs,
                xyz_to_linear_srgb,
                linear_to_srgb,
                title=f"Mappage tonal - {basename}",
            )

            # Utiliser Reinhard pour les images finales et comparaisons
            xyz_tonemapped_reinhard = tonemap_reinhard(xyz_image)
            rgb_linear_reinhard = xyz_to_linear_srgb(xyz_tonemapped_reinhard)
            rgb_linear_reinhard = np.clip(rgb_linear_reinhard, 0, 1)
            srgb_reinhard = linear_to_srgb(rgb_linear_reinhard)

            # Aussi créer la version linéaire
            xyz_tonemapped_linear = tonemap_linear(xyz_image)
            rgb_linear_linear = xyz_to_linear_srgb(xyz_tonemapped_linear)
            rgb_linear_linear = np.clip(rgb_linear_linear, 0, 1)
            srgb_linear = linear_to_srgb(rgb_linear_linear)

            # Sauvegarder les résultats
            for name, img in srgb_results.items():
                save_tiff16(
                    img, os.path.join(output_dir, f"{basename}_{name.lower()}.tiff")
                )

            # Comparaison OETF (utiliser Reinhard)
            print("  [B] Comparaison OETF...")
            create_oetf_comparison_figure(
                rgb_linear_reinhard,
                srgb_reinhard,
                os.path.join(output_dir, f"{basename}_oetf_comparison.png"),
                title=f"OETF sRGB - {basename}",
            )

            # Quantiser les deux versions
            img_8bit_reinhard = quantize_to_8bit(srgb_reinhard)
            img_8bit_linear = quantize_to_8bit(srgb_linear)

            # Analyse JPEG: Sauvegarder en plusieurs qualités (utiliser Reinhard)
            print("  [C] Analyse JPEG - Sauvegarde en multiple qualités...")
            qualities = [95, 75, 50, 25]
            jpeg_results = save_jpeg_multiple_qualities(img_8bit_reinhard, basename, output_dir, qualities)

            # Sauvegarder aussi en PNG pour comparaison
            png_path = os.path.join(output_dir, f"{basename}_quality_png.png")
            png_size = save_png(img_8bit_reinhard, png_path)

            # Stocker les tailles de fichiers pour le rapport
            jpeg_analysis = {quality: filesize for quality, (_, filesize) in jpeg_results.items()}
            jpeg_analysis['png'] = png_size
            result["jpeg_analysis"] = jpeg_analysis

            # Créer une figure de comparaison des qualités JPEG
            print("  [D] Création de la figure de comparaison JPEG...")
            create_jpeg_quality_comparison_figure(
                output_dir,
                basename,
                qualities,
                os.path.join(output_dir, f"{basename}_jpeg_quality_comparison.png"),
                title=f"Comparaison qualités JPEG - {basename}"
            )

            # Sauvegarder les images finales en JPEG qualité 95 (LES DEUX VERSIONS)
            final_jpg_reinhard = os.path.join(output_dir, f"{basename}_final_reinhard.jpg")
            save_jpeg(img_8bit_reinhard, final_jpg_reinhard, quality=95)

            final_jpg_linear = os.path.join(output_dir, f"{basename}_final_linear.jpg")
            save_jpeg(img_8bit_linear, final_jpg_linear, quality=95)

            # Aussi sauvegarder une copie générique "final.jpg" (Reinhard par défaut)
            final_jpg = os.path.join(output_dir, f"{basename}_final.jpg")
            save_jpeg(img_8bit_reinhard, final_jpg, quality=95)

            # Analyse de plage dynamique (utiliser Reinhard)
            print("  [E] Analyse de plage dynamique...")
            dr_analysis = analyze_dynamic_range(rgb_linear_reinhard)
            result["dynamic_range"] = dr_analysis
            print(
                f"    Plage dynamique: {dr_analysis['dynamic_range_stops']:.1f} stops"
            )

            create_dynamic_range_figure(
                rgb_linear_reinhard,
                srgb_reinhard,
                dr_analysis,
                os.path.join(output_dir, f"{basename}_dynamic_range.png"),
                title=f"Plage dynamique - {basename}",
            )

            results.append(result)

        except Exception as e:
            print(f"\nErreur lors du traitement de {tiff_path}: {e}")
            import traceback

            traceback.print_exc()

    if results:
        generate_report(results, output_dir)

    print(f"\n{'=' * 60}")
    print(f"Terminé! {len(results)} image(s) traitée(s) → {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="TP1 Section 4: Mappage Tonal et Encodage"
    )
    parser.add_argument("--input-dir", "-i", default="images_intermediaires_sec3")
    parser.add_argument("--output-dir", "-o", default="images_intermediaires_sec4")
    parser.add_argument("--suffix", "-s", default="_camera_xyz.tiff")

    args = parser.parse_args()
    process_display_encoding(args.input_dir, args.output_dir, args.suffix)