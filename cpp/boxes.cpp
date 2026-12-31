// Turns the raw output of the detector into people and possible warnings.
// Built twice from this one file: as WebAssembly for the page and as a native library for the tests.
// No memory is allocated: the caller writes into input() and reads from output().

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// Order as in src/safety_detector/classes.py.
enum Class : int { kPerson, kHelmet, kNoHelmet, kVest, kNoVest, kClasses };
enum Status : int { kNotSeen, kWorn, kPossiblyMissing };

constexpr int kMaxRows = 3549;  // 52*52 + 26*26 + 13*13 grid cells for 416 pixels
constexpr int kInputColumns = 5 + kClasses;  // centre x, centre y, width, height, object, classes
constexpr int kOutputColumns = 9;  // class, score, x1, y1, x2, y2, person, helmet, vest
constexpr int kMaxFound = 300;     // as in LibreYOLO

struct Box {
  float x1, y1, x2, y2, score;
  int label;
};

float input_rows[kMaxRows * kInputColumns];
float output_rows[kMaxFound * kOutputColumns];
Box candidates[kMaxRows];
Box found[kMaxFound];
int owner[kMaxFound];
float class_limits[kClasses];

float smaller(float a, float b) { return a < b ? a : b; }
float larger(float a, float b) { return a > b ? a : b; }
float clamp(float value, float high) { return larger(0.0F, smaller(value, high)); }
float area(const Box& box) { return (box.x2 - box.x1) * (box.y2 - box.y1); }

float shared_area(const Box& a, const Box& b) {
  const float width = smaller(a.x2, b.x2) - larger(a.x1, b.x1);
  const float height = smaller(a.y2, b.y2) - larger(a.y1, b.y1);
  return width > 0 && height > 0 ? width * height : 0.0F;
}

// Highest score first; equal scores keep their order.
// shortcut: insertion sort, fine for the few hundred rows above the limits; at most 3,549 rows.
void sort_by_score(Box* boxes, int count) {
  for (int i = 1; i < count; ++i) {
    const Box moving = boxes[i];
    int place = i;
    while (place > 0 && boxes[place - 1].score < moving.score) {
      boxes[place] = boxes[place - 1];
      --place;
    }
    boxes[place] = moving;
  }
}

// Do they overlap (shared part of their joint area) by more than limit?
bool overlap(const Box& a, const Box& b, float limit) {
  const float both = shared_area(a, b);
  return both > limit * (area(a) + area(b) - both);
}

// Keeps the best box of each class where several overlap by more than max_overlap.
int remove_doubles(int count, float max_overlap) {
  int kept = 0;
  for (int i = 0; i < count && kept < kMaxFound; ++i) {
    const Box& box = candidates[i];
    bool keep = true;
    for (int j = 0; j < kept && keep; ++j) {
      keep = found[j].label != box.label || !overlap(found[j], box, max_overlap);
    }
    if (keep) found[kept++] = box;
  }
  return kept;
}

// The person an item belongs to: most of the item lies inside the person. When people overlap, the
// person whose head (or chest) is nearest to the item wins.
int find_person(const Box& item, int count) {
  const bool head = item.label == kHelmet || item.label == kNoHelmet;
  const float x = (item.x1 + item.x2) / 2;
  const float y = (item.y1 + item.y2) / 2;
  int best = -1;
  float best_distance = 0;
  for (int i = 0; i < count; ++i) {
    const Box& person = found[i];
    if (person.label != kPerson) continue;
    if (shared_area(item, person) < 0.6F * area(item)) continue;
    const float width = person.x2 - person.x1;
    const float height = person.y2 - person.y1;
    const float across = (x - (person.x1 + person.x2) / 2) / width;
    const float down = (y - person.y1) / height - (head ? 0.08F : 0.35F);
    const float distance = across * across + down * down;
    if (best < 0 || distance < best_distance) {
      best = i;
      best_distance = distance;
    }
  }
  return best;
}

// The status of one person from two opposite classes. For heads the higher item decides, so that a
// helmet carried in the hand does not count as worn; for torsos the better score decides.
// Where a helmet wins but a bare head covers the same place (overlap above same_head), the detector
// is in doubt, and doubt is a warning. For vests this gave mostly false marks on validation.
Status status(int person, int count, int worn, int missing, float same_head) {
  int best = -1;
  for (int i = 0; i < count; ++i) {
    if (owner[i] != person || (found[i].label != worn && found[i].label != missing)) continue;
    const bool better = best < 0 || (worn == kHelmet ? found[i].y1 + found[i].y2 <
                                                           found[best].y1 + found[best].y2
                                                     : found[i].score > found[best].score);
    if (better) best = i;
  }
  if (best < 0) return kNotSeen;
  if (found[best].label == missing) return kPossiblyMissing;
  if (worn != kHelmet) return kWorn;
  for (int i = 0; i < count; ++i) {
    if (owner[i] == person && found[i].label == missing &&
        overlap(found[i], found[best], same_head)) {
      return kPossiblyMissing;
    }
  }
  return kWorn;
}

}  // namespace

EXPORT float* input() { return input_rows; }
EXPORT const float* output() { return output_rows; }
EXPORT float* limits() { return class_limits; }  // lowest score per class

// rows: rows written to input(). width, height: size of the original image. ratio: how much it was
// shrunk for the detector. Returns the number of rows in output(), or -1 for impossible arguments.
EXPORT int find(int rows, float width, float height, float ratio, float max_overlap,
                float same_head) {
  if (rows < 0 || rows > kMaxRows || !(ratio > 0) || !(width > 0) || !(height > 0)) return -1;
  int count = 0;
  for (int row = 0; row < rows; ++row) {
    const float* values = input_rows + row * kInputColumns;
    int label = 0;
    for (int c = 1; c < kClasses; ++c) {
      if (values[5 + c] > values[5 + label]) label = c;
    }
    const float score = values[4] * values[5 + label];
    if (!(score >= class_limits[label])) continue;  // also drops NaN
    const float half_width = values[2] / 2;
    const float half_height = values[3] / 2;
    const Box box{clamp((values[0] - half_width) / ratio, width),
                  clamp((values[1] - half_height) / ratio, height),
                  clamp((values[0] + half_width) / ratio, width),
                  clamp((values[1] + half_height) / ratio, height),
                  score,
                  label};
    if (box.x2 > box.x1 && box.y2 > box.y1) candidates[count++] = box;
  }
  sort_by_score(candidates, count);
  count = remove_doubles(count, max_overlap);
  for (int i = 0; i < count; ++i) {
    owner[i] = found[i].label == kPerson ? i : find_person(found[i], count);
  }
  for (int i = 0; i < count; ++i) {
    const bool person = found[i].label == kPerson;
    float* out = output_rows + i * kOutputColumns;
    out[0] = static_cast<float>(found[i].label);
    out[1] = found[i].score;
    out[2] = found[i].x1;
    out[3] = found[i].y1;
    out[4] = found[i].x2;
    out[5] = found[i].y2;
    out[6] = static_cast<float>(owner[i]);
    out[7] = static_cast<float>(person ? status(i, count, kHelmet, kNoHelmet, same_head) : kNotSeen);
    out[8] = static_cast<float>(person ? status(i, count, kVest, kNoVest, same_head) : kNotSeen);
  }
  return count;
}
