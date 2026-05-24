# Uncrop AI

A simple python application to outpaint (uncrop) images using the stable diffusion pipeline. It adds masked borders to the edges and runs diffusion to fill in the missing content seamlessly.

## Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

You can run the main pipeline by executing:

```bash
python main.py
```

To verify the outpainting model without full integration, run:

```bash
python verify_pipeline.py
```

## Example Results

**Input Image:**
![Input](assets/input.png)

**Mask Applied:**
![Mask](assets/mask.png)

**Final Result:**
![Result](assets/result.png)
