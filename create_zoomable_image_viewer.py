#!/usr/bin/env python3
"""
Create simple HTML viewer with zoom/pan for the phylogenetic tree PNGs
"""

import base64

def image_to_base64(image_path):
    """Convert image to base64 for embedding"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def create_zoomable_html(output_file):
    """Create HTML with zoomable image viewer"""

    # Convert images to base64
    print("Converting images to base64...")
    img_16s = image_to_base64('16s_disease_phylogenetic_tree.png')
    img_smg = image_to_base64('smg_disease_phylogenetic_tree.png')

    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Zoomable Phylogenetic Trees - PD vs HC</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css" />
    <script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 0;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 100%;
            margin: 0 auto;
            background-color: white;
        }}
        .header {{
            background-color: #4CAF50;
            color: white;
            padding: 20px;
            text-align: center;
        }}
        h1 {{
            margin: 0;
            font-size: 24px;
        }}
        .button-container {{
            text-align: center;
            padding: 20px;
            background-color: #f9f9f9;
            border-bottom: 2px solid #ddd;
        }}
        .dataset-button {{
            padding: 15px 30px;
            margin: 0 10px;
            font-size: 16px;
            font-weight: bold;
            border: 2px solid #4CAF50;
            background-color: white;
            color: #4CAF50;
            cursor: pointer;
            border-radius: 5px;
            transition: all 0.3s;
        }}
        .dataset-button:hover {{
            background-color: #4CAF50;
            color: white;
        }}
        .dataset-button.active {{
            background-color: #4CAF50;
            color: white;
        }}
        .tree-viewer {{
            display: none;
            width: 100%;
            height: calc(100vh - 180px);
            position: relative;
            overflow: auto;
            background-color: #f0f0f0;
        }}
        .tree-viewer.active {{
            display: block;
        }}
        .image-container {{
            width: 100%;
            height: 100%;
            position: relative;
            overflow: hidden;
        }}
        .zoomable-image {{
            display: block;
            margin: 0 auto;
            cursor: move;
            transform-origin: center center;
        }}
        .controls {{
            position: absolute;
            top: 10px;
            right: 10px;
            z-index: 1000;
            background: white;
            padding: 10px;
            border-radius: 5px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        }}
        .control-btn {{
            display: block;
            width: 40px;
            height: 40px;
            margin: 5px 0;
            font-size: 20px;
            border: 1px solid #ddd;
            background: white;
            cursor: pointer;
            border-radius: 3px;
        }}
        .control-btn:hover {{
            background: #f0f0f0;
        }}
        .instructions {{
            padding: 15px;
            background-color: #e7f3fe;
            border-left: 4px solid #2196F3;
            margin: 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Zoomable Phylogenetic Trees of Disease-Associated Bacteria</h1>
        </div>

        <div class="instructions">
            <strong>How to use:</strong>
            • Click buttons to switch between datasets •
            Scroll to zoom in/out •
            Click and drag to pan •
            Use +/- buttons for precise zoom control •
            Click "Reset" to return to original view
        </div>

        <div class="button-container">
            <button class="dataset-button active" onclick="showTree('16s')">16S rRNA Dataset (125 markers)</button>
            <button class="dataset-button" onclick="showTree('smg')">Shotgun Metagenomics Dataset (567 markers)</button>
        </div>

        <div id="tree-16s" class="tree-viewer active">
            <div class="controls">
                <button class="control-btn" onclick="zoomIn('16s')">+</button>
                <button class="control-btn" onclick="zoomOut('16s')">−</button>
                <button class="control-btn" onclick="resetZoom('16s')" title="Reset">⟲</button>
            </div>
            <div class="image-container" id="container-16s">
                <img id="img-16s" src="data:image/png;base64,{img_16s}" class="zoomable-image" />
            </div>
        </div>

        <div id="tree-smg" class="tree-viewer">
            <div class="controls">
                <button class="control-btn" onclick="zoomIn('smg')">+</button>
                <button class="control-btn" onclick="zoomOut('smg')">−</button>
                <button class="control-btn" onclick="resetZoom('smg')" title="Reset">⟲</button>
            </div>
            <div class="image-container" id="container-smg">
                <img id="img-smg" src="data:image/png;base64,{img_smg}" class="zoomable-image" />
            </div>
        </div>
    </div>

    <script>
        // State for each image
        const state = {{
            '16s': {{ scale: 1, translateX: 0, translateY: 0, isDragging: false, startX: 0, startY: 0 }},
            'smg': {{ scale: 1, translateX: 0, translateY: 0, isDragging: false, startX: 0, startY: 0 }}
        }};

        function showTree(dataset) {{
            // Hide all trees
            document.querySelectorAll('.tree-viewer').forEach(el => {{
                el.classList.remove('active');
            }});

            // Remove active class from all buttons
            document.querySelectorAll('.dataset-button').forEach(btn => {{
                btn.classList.remove('active');
            }});

            // Show selected tree and activate button
            if (dataset === '16s') {{
                document.getElementById('tree-16s').classList.add('active');
                document.querySelectorAll('.dataset-button')[0].classList.add('active');
            }} else {{
                document.getElementById('tree-smg').classList.add('active');
                document.querySelectorAll('.dataset-button')[1].classList.add('active');
            }}
        }}

        function updateTransform(dataset) {{
            const s = state[dataset];
            const img = document.getElementById('img-' + dataset);
            img.style.transform = `translate(${{s.translateX}}px, ${{s.translateY}}px) scale(${{s.scale}})`;
        }}

        function zoomIn(dataset) {{
            state[dataset].scale *= 1.2;
            updateTransform(dataset);
        }}

        function zoomOut(dataset) {{
            state[dataset].scale /= 1.2;
            updateTransform(dataset);
        }}

        function resetZoom(dataset) {{
            state[dataset].scale = 1;
            state[dataset].translateX = 0;
            state[dataset].translateY = 0;
            updateTransform(dataset);
        }}

        // Setup zoom and pan for both images
        ['16s', 'smg'].forEach(dataset => {{
            const img = document.getElementById('img-' + dataset);
            const container = document.getElementById('container-' + dataset);

            // Wheel zoom
            container.addEventListener('wheel', (e) => {{
                e.preventDefault();
                const delta = e.deltaY > 0 ? 0.9 : 1.1;
                state[dataset].scale *= delta;
                updateTransform(dataset);
            }});

            // Mouse drag to pan
            img.addEventListener('mousedown', (e) => {{
                e.preventDefault();
                state[dataset].isDragging = true;
                state[dataset].startX = e.clientX - state[dataset].translateX;
                state[dataset].startY = e.clientY - state[dataset].translateY;
                img.style.cursor = 'grabbing';
            }});

            container.addEventListener('mousemove', (e) => {{
                if (state[dataset].isDragging) {{
                    e.preventDefault();
                    state[dataset].translateX = e.clientX - state[dataset].startX;
                    state[dataset].translateY = e.clientY - state[dataset].startY;
                    updateTransform(dataset);
                }}
            }});

            container.addEventListener('mouseup', () => {{
                if (state[dataset].isDragging) {{
                    state[dataset].isDragging = false;
                    img.style.cursor = 'move';
                }}
            }});

            container.addEventListener('mouseleave', () => {{
                if (state[dataset].isDragging) {{
                    state[dataset].isDragging = false;
                    img.style.cursor = 'move';
                }}
            }});
        }});
    </script>
</body>
</html>
"""

    with open(output_file, 'w') as f:
        f.write(html_content)


def main():
    print("=" * 70)
    print("CREATING ZOOMABLE PHYLOGENETIC TREE VIEWER")
    print("=" * 70)

    output_file = 'interactive_phylogenetic_trees.html'
    print(f"\nCreating {output_file}...")

    create_zoomable_html(output_file)

    print("\n" + "=" * 70)
    print("ZOOMABLE VIEWER COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Output file: {output_file}")
    print("\nFeatures:")
    print("  • Exact same images from the PNGs")
    print("  • Smooth zoom in/out with mouse wheel")
    print("  • Click and drag to pan around")
    print("  • +/- buttons for zoom control")
    print("  • Reset button to return to original view")
    print("  • Switch between 16S and SMG datasets")
    print("\nOpen the HTML file in your web browser to explore!")


if __name__ == "__main__":
    main()
