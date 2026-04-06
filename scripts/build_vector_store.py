"""
首次运行前必须执行此脚本，构建向量库
python scripts/build_vector_store.py
"""
import sys
sys.path.append(".")

from src.vector_store_builder import VectorStoreBuilder

if __name__ == "__main__":
    builder = VectorStoreBuilder()
    print("开始构建向量库（首次构建可能需要几分钟）...")
    builder.build_all_stores()
    print("✅ 所有科室向量库构建完成！")