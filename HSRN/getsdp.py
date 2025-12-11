import json
import gc
import hanlp
from hanlp_common.conll import CoNLLSentence
from hanlp.utils.lang.en.english_tokenizer import tokenize_english
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

tagger = hanlp.load(hanlp.pretrained.pos.PTB_POS_RNN_FASTTEXT_EN)

semantic_parser = hanlp.load(hanlp.pretrained.sdp.SEMEVAL15_DM_BIAFFINE_EN)


output_file = 'dev_caps_sdp.json'


start_line = 0
end_line = 100000

if start_line == 0:
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('[')


batch_results = []
batch_count = 0

with open('dev_caps.txt', 'r', encoding='utf-8') as file:
    for index, sentence in enumerate(file, start=1):
        if batch_count < start_line:
            batch_count+=1
            continue
        elif batch_count >  end_line:
            break

        text = sentence.strip()
        words = tokenize_english(text)
        pos_tags = tagger([words])[0]

        pairs = list(zip(words, pos_tags))

        tree = semantic_parser(pairs)  # type:CoNLLSentence
        length = len(tree)
        split_tree = []
        for index in range(0, length):
            line_tree = str(tree[index]).split('\t')
            split_tree.append(line_tree)

        processed_data = []
        for sublist in split_tree:
            current_sublist = []
            while sublist:
                item = sublist.pop(0)
                if item.startswith('_\n'):
                    parts = item.split('\n', 1)
                    if parts[0]:
                        processed_data.append(current_sublist)
                        current_sublist = []
                    if parts[1]:
                        current_sublist.append(parts[1])
                else:
                    current_sublist.append(item)

            if not sublist:
                processed_data.append(current_sublist)

        root_first_positions = [sublist[0] for sublist in processed_data if sublist[7] == 'ROOT']

        new_tuples = []
        for sublist in processed_data:
            first_position = int(sublist[0])
            seventh_position = sublist[6]
            if seventh_position in root_first_positions:
                new_tuples.append([int(seventh_position), first_position])
            else:
                new_tuples.append([first_position, int(seventh_position)])

        batch_results.append(new_tuples)

        batch_count += 1
        if batch_count %2000 == 0 :
            with open(output_file, 'a', encoding='utf-8') as f:
                for i,result in enumerate(batch_results):
                    f.write(json.dumps(result, ensure_ascii=False))
                    f.write(', ')
                batch_results = []
            print(f'Processed {batch_count} lines and appended results to {output_file}')
             
#print(batch_results)
if len(batch_results) != 0:
    #print("in")
    with open(output_file, 'a', encoding='utf-8') as f:
        for i,result in enumerate(batch_results):
            f.write(json.dumps(result, ensure_ascii=False))
            f.write(',')
        print(f'Processed appended results to {output_file}')


print(f"All data from line {start_line} to line {end_line} has been appended to {output_file}")
print("Processing completed.")
