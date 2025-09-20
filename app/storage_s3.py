# app/storage_s3.py (simple, replaceable)
import boto3
from botocore.exceptions import ClientError

s3 = boto3.client("s3")


def download_s3_object(bucket: str, key: str, dest_path: str):
    try:
        s3.download_file(bucket, key, dest_path)
    except ClientError as e:
        raise FileNotFoundError(f"S3 object {bucket}/{key} not found: {e}")


def upload_file_to_s3(local_path: str, bucket: str, key: str):
    s3.upload_file(local_path, bucket, key)
