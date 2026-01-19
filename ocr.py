from pdf2image import convert_from_bytes
import pytesseract

def extract_text_with_ocr(pdf_bytes):
    print("No text found → running OCR")

    images = convert_from_bytes(
        pdf_bytes,
        dpi=150,        # lower DPI = faster
        thread_count=4, # parallel
        fmt="jpeg"
    )

    text = []
    for i, img in enumerate(images):
        print(f"OCR page {i+1}")
        page_text = pytesseract.image_to_string(img, lang="eng")
        text.append(page_text)

    return "\n".join(text)
