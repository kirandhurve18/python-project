import vertexai
from vertexai.preview.vision_models import ImageGenerationModel
from google.oauth2 import service_account
import os
import time

# import shutil
import concurrent.futures
import threading
from typing import List, Dict, Tuple

from .storage_s3 import download_s3_object, upload_file_to_s3, generate_s3_url

# Path to Google Cloud Service Account key file
SERVICE_ACCOUNT_FILE = os.environ.get("IMAGEGEN_SA_KEY", "imgen-service-account.json")

# Ensure Service Account file exists
if not os.path.exists(SERVICE_ACCOUNT_FILE):
    raise FileNotFoundError(f"Service account file '{SERVICE_ACCOUNT_FILE}' not found!")

# Load credentials & initialize Vertex AI
credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE
)
vertexai.init(
    project=credentials.project_id,
    location=os.environ.get("VERTEXAI_LOCATION", "asia-south1"),
    credentials=credentials,
)
model = ImageGenerationModel.from_pretrained("imagen-3.0-generate-002")


class ImageGenerator:
    def __init__(self, bucket_name: str):
        self.bucket_name = bucket_name
        self.processed_count = 0
        self.total_count = 0
        self.lock = threading.Lock()

    def clean_filename(self, dish_name: str) -> str:
        """Clean dish name for filename compatibility and remove extra spaces"""
        cleaned = " ".join(dish_name.strip().split())
        cleaned = (
            cleaned.replace("/", "")
            .replace("\\", "")
            .replace(":", "")
            .replace("*", "")
            .replace("?", "")
            .replace("<", "")
            .replace(">", "")
            .replace("|", "")
            .replace('"', "")
        )
        return " ".join(cleaned.split())

    def format_food_prompt(self, dish_name: str, short_des: str, long_des: str) -> str:
        """Generate optimized prompt for food images"""
        return (
            f"Generate a professional high-quality image of {dish_name}. "
            f"{short_des}. {long_des}. "
            f"Styled beautifully with garnishing, vibrant colors, and studio lighting."
        )

    def categorize_dishes(self, items: List[Dict]) -> Tuple[List[tuple], List[tuple]]:
        """Separate dishes into 'existing' and 'to_generate' categories"""
        self.total_count = len(items)

        existing_images = []
        images_to_generate = []

        print("🔍 Checking S3 bucket for existing images...")

        for item in items:
            dish = item.get("item")
            short = item.get("item_sdesc", "")
            long = item.get("item_ldesc", "")
            clean_name = self.clean_filename(dish)
            s3_key = f"images/{clean_name}.jpg"

            # Check if image exists in S3
            url = generate_s3_url(self.bucket_name, s3_key)
            try:
                # Try to download metadata (HEAD request)
                download_s3_object(self.bucket_name, s3_key, f"/tmp/{clean_name}.jpg")
                existing_images.append((item, s3_key, url))
            except Exception:
                images_to_generate.append((item, short, long))

        print(f"✅ Found {len(existing_images)} existing images")
        print(f"🔄 Need to generate {len(images_to_generate)} new images")

        return existing_images, images_to_generate

    def copy_existing_images(self, existing_images: List):
        """Just map existing S3 images into items"""
        for item, s3_key, url in existing_images:
            with self.lock:
                self.processed_count += 1
            item["image"] = url
            print(
                f"📋 Reused ({self.processed_count}/{self.total_count}): {item['item']}"
            )

    def generate_single_image(self, dish_data) -> bool:
        """Generate a single image with retry logic"""
        item, short_des, long_des = dish_data
        dish_name = item.get("item")
        clean_name = self.clean_filename(dish_name)
        s3_key = f"images/{clean_name}.jpg"
        local_tmp = f"/tmp/{clean_name}.jpg"

        prompt = self.format_food_prompt(dish_name, short_des, long_des)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = model.generate_images(
                    prompt=prompt,
                    number_of_images=1,
                    language="en",
                    aspect_ratio="1:1",
                    safety_filter_level="block_some",
                )

                if response and response.images:
                    response.images[0].save(local_tmp)
                    upload_file_to_s3(local_tmp, self.bucket_name, s3_key)
                    os.remove(local_tmp)

                    url = generate_s3_url(self.bucket_name, s3_key)
                    item["image"] = url

                    with self.lock:
                        self.processed_count += 1
                    print(
                        f"🎨 Generated ({self.processed_count}/{self.total_count}): {dish_name}"
                    )
                    return True

            except Exception as e:
                print(
                    f"⚠️ Attempt {attempt + 1} failed for {dish_name}: {str(e)[:100]}..."
                )
                if attempt < max_retries - 1:
                    time.sleep(1)

        print(f"❌ Failed to generate {dish_name} after {max_retries} attempts")
        with self.lock:
            self.processed_count += 1
        return False

    def generate_new_images(self, images_to_generate: List):
        """Generate new images with optimal threading"""
        if not images_to_generate:
            print("🎉 No new images to generate!")
            return

        max_workers = 4
        print(
            f"🚀 Starting generation of {len(images_to_generate)} images with {max_workers} threads..."
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.generate_single_image, dish_data): dish_data[
                    0
                ].get("item")
                for dish_data in images_to_generate
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"❌ Exception for {futures[future]}: {e}")

    def generate_item_images(self, items: List[Dict]) -> List[Dict]:
        """Main entrypoint: enrich items with images"""
        start_time = time.time()
        print("🚀 Starting image generation pipeline...")
        print("=" * 60)

        existing_images, images_to_generate = self.categorize_dishes(items)

        if existing_images:
            self.copy_existing_images(existing_images)

        if images_to_generate:
            self.generate_new_images(images_to_generate)

        print("\n" + "=" * 60)
        print("🎯 IMAGE PROCESSING COMPLETE!")
        print(f"📊 Total processed: {self.processed_count}/{self.total_count}")
        print(f"⏱️ Time: {time.time() - start_time:.2f} sec")

        return items


def generate_item_images(items: List[Dict], bucket_name: str) -> List[Dict]:
    """
    Convenience wrapper for microservice calls.
    """
    generator = ImageGenerator(bucket_name=bucket_name)
    return generator.generate_item_images(items)
