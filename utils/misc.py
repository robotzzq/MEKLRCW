def list2dict(data_list):
    data_dict = {}
    for data in data_list:
        data_dict.update(data)
    return data_dict
