#pragma once

#include <cstdint>
#include <vector>
#include <string>

/*
╔═══════════════════════════════════════════════════════════════════════════╗
║                     ФОРМАТ ФАЙЛА МОДЕЛИ (LMOD)                          ║
╚═══════════════════════════════════════════════════════════════════════════╝

СТРУКТУРА ФАЙЛА:
────────────────────────────────────────────────────────────────────────────
  ┌─────────────────────┐
  │ FileHeader (32 байта) │ ← смещение 0
  │ • magic: "LMOD"     │
  │ • version           │
  │ • num_tensors       │
  │ • catalog_offset    │
  │ • data_offset       │
  └─────────────────────┘
           ↓
  ┌─────────────────────────────────────┐
  │ КАТАЛОГ (Catalog) (смещение зависит │ ← catalog_offset
  │ от catalog_offset)                  │
  ├─────────────────────────────────────┤
  │ 1. StringTable                      │
  │    └─ null-terminated строки имён   │
  │       тензоров (например:           │
  │       "transformer.wte.weight\0"    │
  │       "transformer.h.0.attn\0")     │
  ├─────────────────────────────────────┤
  │ 2. ShapesBlob                       │
  │    └─ упакованные массивы int32     │
  │       размерностей (shape)          │
  │       (например: [768, 768])        │
  ├─────────────────────────────────────┤
  │ 3. CatalogEntry[]                   │
  │    └─ массив из num_tensors записей │
  │       с метаданными каждого тензора │
  │       (offsets, dtype, размеры)     │
  └─────────────────────────────────────┘
           ↓
  ┌─────────────────────┐
  │ Данные тензоров     │ ← data_offset
  │ (сырые байты)       │
  │ Контигуальное       │
  │ хранилище всех      │
  │ тензорных данных    │
  └─────────────────────┘

АЛГОРИТМ ЗАГРУЗКИ:
────────────────────────────────────────────────────────────────────────────
  1️  Читаем FileHeader с начала файла
     • Проверяем magic == "LMOD"
     • Проверяем версию формата
     • Извлекаем: num_tensors, catalog_offset, data_offset

  2️  Переходим к catalog_offset и читаем метаданные каталога
     • StringTable: таблица строк для имён тензоров
     • ShapesBlob: данные о размерностях тензоров
     • CatalogEntry[]: массив num_tensors записей

  3️  Для каждого CatalogEntry[i] создаём TensorMeta:
     • name_off       → ищем строку в StringTable    → имя тензора
     • shape_off, ndim → ищем в ShapesBlob           → вектор shape
     • dtype          → преобразуем в enum DType      → тип данных
     • data_off       → добавляем к data_offset       → абсолютное смещение
     • data_size      → берём напрямую                → размер в байтах

  4️  Индексируем все TensorMeta в Map<name, TensorMeta> для быстрого поиска


*/

namespace model {

// Типы данных тензоров с строгой типизацией
enum class DType : uint16_t { 
    FP32 = 0,
    FP16 = 1,
    INT8 = 2,
    INT32 = 3
};

struct TensorMeta {
    std::string name; // name - имя тензора, например, "transformer.h.0.attn.c_attn.weight"
    DType dtype; // dtype - тип данных тензора
    std::vector<int> shape; // shape - размерности тензора, например, [768, 768]
    uint64_t offset; // offset - смещение в файле, где хранятся данные тензора
    uint64_t size; // size - размер данных тензора в байтах
};


#pragma pack(push, 1) // Fixed: Выключаем паддинг для структур
struct FileHeader { 
    char magic[4];       // "LMOD" - символьное имя 4 байта
    uint16_t version;    // Версия формата файла
    uint8_t endianness;  // 0 - little-endian, 1 - big-endian
    uint32_t num_tensors; // Количество тензоров в каталоге
    uint64_t catalog_offset; // байтовое смещение от начала файла к каталогу тензоров
    uint64_t data_offset; //  байтовое смещение от начала файла к данным тензоров
};


// Строка таблицы для одного тензора. Она хранит где взять имя, dtype, размерности и данные тензора
struct CatalogEntry {
    uint32_t name_off;
    uint16_t dtype;
    uint8_t ndim;
    uint8_t reserved;
    uint32_t shape_off;
    uint64_t data_off;
    uint64_t data_size;
};
#pragma pack(pop)

} // namespace model
