import json
import os
import shutil

# ---------------------------------------------------------
# ใส่ Path ของไฟล์ที่คุณต้องการแก้ตรงนี้
target_file = "dataset/blight_only.v5i.coco/valid/_annotations.coco.json"
# ---------------------------------------------------------

def clean_ghost_classes(json_path):
    if not os.path.exists(json_path):
        print(f"❌ ไม่พบไฟล์: {json_path}")
        return

    print(f"🛠️  กำลังแก้ไขไฟล์: {json_path}")

    # 1. สร้าง Backup ก่อนแก้ไข
    backup_path = json_path + ".bak"
    shutil.copy(json_path, backup_path)
    print(f"💾 Backup ไฟล์เดิมไว้ที่: {backup_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. นับจำนวน Annotation ของแต่ละคลาส
    # สร้าง Set ของ ID ที่มีการใช้งานจริงใน annotations
    used_category_ids = set()
    if 'annotations' in data:
        for ann in data['annotations']:
            used_category_ids.add(ann['category_id'])

    # 3. คัดแยก Categories
    original_categories = data['categories']
    new_categories = []
    removed_names = []

    for cat in original_categories:
        if cat['id'] in used_category_ids:
            new_categories.append(cat)
        else:
            # ถ้า ID นี้ไม่อยู่ในรายการที่ถูกใช้งาน (Count = 0)
            removed_names.append(f"{cat['name']} (ID: {cat['id']})")

    # 4. อัปเดตข้อมูลและบันทึก
    if not removed_names:
        print("✅ ไม่พบคลาสขยะ (ไฟล์ปกติอยู่แล้ว)")
        # ลบ backup ทิ้งถ้าไม่ได้แก้อะไร (หรือจะเก็บไว้ก็ได้)
        # os.remove(backup_path) 
    else:
        data['categories'] = new_categories
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            
        print("\n🗑️  ลบคลาสเหล่านี้ออกไปแล้ว:")
        for name in removed_names:
            print(f"   - ❌ {name}")
            
        print(f"\n✅ บันทึกไฟล์ใหม่เรียบร้อย!")
        print(f"   เหลือคลาสทั้งหมด: {len(new_categories)} คลาส")

# รันฟังก์ชัน
clean_ghost_classes(target_file)