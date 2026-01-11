import json
import os

# ---------------------------------------------------------
# เปลี่ยน Path ตรงนี้ให้ตรงกับไฟล์ของคุณ
json_file_path = "dataset/blight_only.v5i.coco/valid/_annotations.coco.json" 
# ---------------------------------------------------------

def inspect_coco_classes(json_path):
    if not os.path.exists(json_path):
        print(f"❌ ไม่พบไฟล์: {json_path}")
        return

    print(f"กำลังตรวจสอบไฟล์: {json_path} ...\n")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. ดึงข้อมูล Categories (ชื่อคลาสและ ID)
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # 2. นับจำนวน Annotation ของแต่ละคลาส
    annotation_counts = {cat_id: 0 for cat_id in categories}
    
    if 'annotations' in data:
        for ann in data['annotations']:
            cat_id = ann['category_id']
            if cat_id in annotation_counts:
                annotation_counts[cat_id] += 1
            else:
                # กรณีเจอ ID ใน annotation ที่ไม่มีใน list categories (บั๊กของไฟล์)
                print(f"⚠️ พบ Annotation ที่มี Category ID {cat_id} ซึ่งไม่มีชื่อระบุไว้!")

    # 3. แสดงผลลัพธ์
    print(f"{'ID':<5} | {'Class Name':<20} | {'Count (จำนวนที่ Annotate)'}")
    print("-" * 50)
    
    suspicious_classes = []

    for cat_id, name in categories.items():
        count = annotation_counts[cat_id]
        print(f"{cat_id:<5} | {name:<20} | {count}")
        
        # เช็คว่ามีคลาสไหนที่ชื่อแปลกๆ หรือไม่ได้ใช้ไหม
        if count == 0:
            suspicious_classes.append(name)

    print("-" * 50)
    print(f"✅ จำนวนคลาสทั้งหมด: {len(categories)}")
    print(f"✅ จำนวนรูปภาพทั้งหมด: {len(data['images'])}")
    print(f"✅ จำนวน Box ทั้งหมด: {len(data['annotations'])}")
    
    if suspicious_classes:
        print("\n⚠️  คลาสที่น่าสงสัย (มีชื่อแต่ไม่มี Annotation):")
        print(suspicious_classes)
        print("คำแนะนำ: หากไม่ได้ใช้คลาสเหล่านี้ ควรลบออก (Filter Null) ใน Roboflow ก่อน Export")

# เรียกใช้งานฟังก์ชัน
inspect_coco_classes(json_file_path)